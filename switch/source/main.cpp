#include "canvas.hpp"
#include "st/checkpoint.hpp"
#include "st/deko.hpp"
#include "st/train.hpp"

#include <switch.h>
#include <sys/stat.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace studio;
using Clock = std::chrono::steady_clock;

constexpr char kHome[] = "sdmc:/switch/SwitchTrainNX";
constexpr char kDataset[] = "sdmc:/switch/SwitchTrainNX/datasets/train.txt";
constexpr char kCheckpointDir[] = "sdmc:/switch/SwitchTrainNX/checkpoints";
constexpr char kDemoCheckpoint[] = "sdmc:/switch/SwitchTrainNX/checkpoints/demo.stnx";
constexpr char kUserCheckpoint[] = "sdmc:/switch/SwitchTrainNX/checkpoints/txt.stnx";
constexpr char kDemoAdapter[] = "sdmc:/switch/SwitchTrainNX/checkpoints/demo.stna";
constexpr char kUserAdapter[] = "sdmc:/switch/SwitchTrainNX/checkpoints/txt.stna";
constexpr std::size_t kMaxDataset = 2 * 1024 * 1024;
constexpr std::uint64_t kMiB = 1024 * 1024;
constexpr int kMaxContext = 64;

struct Data {
    std::string train;
    std::string validation;
    bool imported = false;
    std::uint64_t id = 0;
};

struct Session {
    st::CheckpointCursor cursor;
    st::Options options;
    std::deque<float> history;
    float throughput = NAN;
    bool dirty = false;
};

Data demo() {
    Data data;
    for (int i = 0; i < 12; ++i) {
        data.train += "The blue train rolls at dawn. The night train returns at dusk.\n";
        data.train += "The blue train carries letters. The night train carries lanterns.\n";
    }
    data.validation = "The blue train rolls by the river. The night train returns to the station.\n"
                      "The blue train carries passengers. The night train carries supplies.\n";
    data.id = dataset_id(data.train, data.validation);
    return data;
}

Data import_txt(std::size_t context) {
    std::ifstream file(kDataset, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (!file || size < 0 || size > static_cast<std::streamoff>(kMaxDataset)) {
        throw std::runtime_error("TXT missing, unreadable, or larger than 2 MiB");
    }
    std::string input(static_cast<std::size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(input.data(), size) || !valid_utf8(input) ||
        input.find('\0') != std::string::npos) {
        throw std::runtime_error("TXT must contain valid UTF-8 text");
    }
    auto split =
        std::min(input.size() * 9 / 10, input.size() - std::min(input.size(), context + 1));
    while (split > 0 && (static_cast<unsigned char>(input[split]) & 0xc0) == 0x80) {
        --split;
    }
    if (split <= context || input.size() - split <= context) {
        throw std::runtime_error("TXT too short for separate training and validation windows");
    }
    Data data{input.substr(0, split), input.substr(split), true};
    data.id = dataset_id(data.train, data.validation);
    return data;
}

std::string number(float value, int digits = 3) {
    if (!std::isfinite(value)) {
        return "--";
    }
    std::array<char, 32> name{};
    std::snprintf(name.data(), name.size(), "%.*f", digits, static_cast<double>(value));
    return name.data();
}

std::string sample_text(const std::vector<std::uint16_t>& tokens) {
    std::string result;
    for (auto token : tokens) {
        if (token >= 32 && token <= 126) {
            result += static_cast<char>(token);
        } else if (token == 9 || token == 10 || token == 13) {
            result += ' ';
        } else if ((token & 0xc0) != 0x80) {
            result += '?';
        }
    }
    return result;
}

class Studio {
  public:
    Studio(bool power_service, bool thermal_service)
        : power_service_(power_service), thermal_service_(thermal_service) {
        refresh_system();
    }

    ~Studio() {
        if (romfs_ready_) {
            gpu_.reset();
            romfsExit();
        }
    }

    void frame(u64 buttons, int touch_action) {
        const auto now = Clock::now();
        if (now - last_probe_ >= std::chrono::seconds(2)) {
            refresh_system();
        }
        if (modal_) {
            if ((buttons & (HidNpadButton_A | HidNpadButton_B)) != 0 || touch_action >= 0) {
                modal_ = false;
            } else if (model_modal_) {
                try {
                    if ((buttons & HidNpadButton_X) != 0) {
                        create_model(false);
                    } else if ((buttons & HidNpadButton_Y) != 0) {
                        create_model(true);
                    }
                } catch (const std::exception& e) {
                    error("Cannot create model", "Modell kann nicht erstellt werden", e);
                }
            }
            return;
        }
        if ((buttons & HidNpadButton_Left) != 0) {
            selection_ = move_action(selection_, -1, 0);
        }
        if ((buttons & HidNpadButton_Right) != 0) {
            selection_ = move_action(selection_, 1, 0);
        }
        if ((buttons & HidNpadButton_Up) != 0) {
            selection_ = move_action(selection_, 0, -1);
        }
        if ((buttons & HidNpadButton_Down) != 0) {
            selection_ = move_action(selection_, 0, 1);
        }
        if ((buttons & HidNpadButton_B) != 0 && running_) {
            running_ = false;
            message("Training stopped", "Training gestoppt");
            autosave();
        }
        if (touch_action >= 0) {
            selection_ = touch_action;
        }
        if ((buttons & HidNpadButton_A) != 0 || touch_action >= 0) {
            run_action(selection_);
        }
        if (running_ && appletGetFocusState() != AppletFocusState_InFocus && !applet_) {
            running_ = false;
            message("Paused when leaving the studio", "Beim Verlassen des Studios pausiert");
            autosave();
        }
        if (running_ && !safe_to_train()) {
            running_ = false;
            autosave();
        }
        if (running_) {
            try {
                step();
            } catch (const std::exception& e) {
                running_ = false;
                error("Training stopped", "Training gestoppt", e);
            }
        }
    }

    void draw(const Canvas& canvas) const {
        const auto& active = session();
        canvas.fill({0, 0, kScreenWidth, kScreenHeight}, graphite);
        canvas.fill({44, 44, 8, 64}, accent);
        canvas.text(70, 42, "SwitchTrain NX", 6);
        canvas.text(72, 96, tr("NATIVE TRAINING STUDIO", "NATIVES TRAININGSSTUDIO"), 2, secondary);
        canvas.text(960, 50, applet_ ? "APPLET MODE" : "APPLICATION MODE", 2, secondary);
        canvas.text(960, 80, tr("OFFLINE  /  EN", "OFFLINE  /  DE"), 2, accent);
        canvas.fill({44, 130, 1192, 1}, rule);

        canvas.box({44, 154, 735, 310}, panel);
        canvas.text(66, 174, tr("LOSS HISTORY", "LOSS-VERLAUF"), 2, secondary);
        canvas.text(640, 174, running_ ? tr("RUNNING", "LAEUFT") : tr("PAUSED", "PAUSIERT"), 2,
                    running_ ? accent : secondary);
        draw_history(canvas);

        canvas.box({795, 154, 441, 310}, panel);
        canvas.text(817, 174, tr("TRAINING SESSION", "TRAININGSSITZUNG"), 2, secondary);
        render_stat(canvas, 208, tr("Step / epoch", "Schritt / Epoche"),
                    std::to_string(training_step()) + " / " + std::to_string(active.cursor.epoch));
        render_stat(canvas, 234, tr("Validation loss", "Validierungs-Loss"),
                    active.cursor.validation_loss ? number(*active.cursor.validation_loss) : "--");
        render_stat(canvas, 260, tr("Perplexity", "Perplexitaet"),
                    active.cursor.validation_loss
                        ? number(std::exp(*active.cursor.validation_loss), 2)
                        : "--");
        render_stat(canvas, 286, tr("Learning rate", "Lernrate"),
                    number(active.options.learning_rate, 4));
        render_stat(canvas, 312, tr("Tokens / second", "Tokens / Sekunde"),
                    number(active.throughput, 1));
        render_stat(canvas, 338, tr("Backend", "Backend"),
                    adapter_ ? (gpu_ ? "LoRA GPU + CPU" : "LoRA CPU")
                             : (gpu_ ? "GPU + CPU" : "CPU FP32"));
        render_stat(canvas, 364, tr("Mapped RAM", "RAM zugewiesen"),
                    memory_used_ ? std::to_string(*memory_used_ / kMiB) + " MiB" : "--");
        render_stat(canvas, 390, tr("Battery / SoC", "Akku / SoC"),
                    (battery_ ? std::to_string(*battery_) + "%" : "--") + std::string(" / ") +
                        (temperature_ ? std::to_string(*temperature_) + " C" : "--"));
        render_stat(canvas, 416, tr("Dataset", "Datensatz"), data_.imported ? "train.txt" : "Demo");

        const std::array<std::string_view, kActionCount> labels{
            running_ ? tr("Pause training", "Pausieren") : tr("Start / Resume", "Start / Weiter"),
            tr("Save checkpoint", "Stand speichern"),
            tr("Load checkpoint", "Stand laden"),
            data_.imported ? tr("Open demo", "Demo laden") : tr("Import TXT", "TXT importieren"),
            tr("Generate text", "Text generieren"),
            tr("CPU self-test", "CPU-Selbsttest"),
            gpu_ ? tr("Use CPU", "CPU verwenden") : tr("Try GPU backend", "GPU testen"),
            tr("Deutsch", "English"),
            tr("Model details", "Modelldetails"),
            adapter_ ? tr("Exit LoRA mode", "LoRA beenden") : tr("Enter LoRA", "LoRA starten")};
        for (int i = 0; i < kActionCount; ++i) {
            const auto bounds = action_bounds(i);
            const bool focus = i == selection_;
            canvas.box(bounds, focus ? selected : panel, focus ? accent : rule);
            canvas.text(bounds.x + 14, bounds.y + 16, labels[static_cast<std::size_t>(i)], 2,
                        focus ? accent : foreground);
        }
        canvas.text(44, 618, std::string_view(status_).substr(0, 99), 2,
                    status_error_ ? warning : secondary);
        canvas.fill({44, 652, 1192, 1}, rule);
        canvas.text(
            44, 673,
            tr("[A] Select    [B] Stop training    [+] Exit    Touch to select",
               "[A] Waehlen    [B] Training stoppen    [+] Beenden    Antippen zum Waehlen"),
            2, foreground);

        if (modal_) {
            canvas.box({153, 212, 974, 295}, panel, accent);
            canvas.text(180, 238, modal_title_, 3, accent);
            constexpr std::size_t line_width = 76;
            const std::string_view text = modal_text_;
            for (std::size_t offset = 0; offset < text.size() && offset < 6 * line_width;
                 offset += line_width) {
                canvas.text(180, 292 + static_cast<int>(offset / line_width) * 25,
                            text.substr(offset, line_width), 2);
            }
            canvas.text(180, 465,
                        model_modal_
                            ? tr("[X] Custom model    [Y] Create Nano    [A/B] Close",
                                 "[X] Eigenes Modell    [Y] Nano erstellen    [A/B] Schliessen")
                            : tr("[A/B] Close", "[A/B] Schliessen"),
                        2, secondary);
        }
    }

    void autosave() {
        if (session().dirty) {
            try {
                save();
            } catch (const std::exception& e) {
                error("Autosave failed", "Automatisches Speichern fehlgeschlagen", e);
            }
        }
    }

  private:
    const char* tr(const char* en, const char* de) const { return german_ ? de : en; }

    Session& session() { return adapter_ ? adapter_session_ : base_session_; }
    const Session& session() const { return adapter_ ? adapter_session_ : base_session_; }

    std::uint64_t training_step() const {
        if (adapter_) {
            return adapter_->state().step;
        }
        return model_ ? model_->state().step : 0;
    }

    void message(const char* en, const char* de) {
        status_ = tr(en, de);
        status_error_ = false;
    }

    void error(const char* en, const char* de, const std::exception& e) {
        status_ = std::string(tr(en, de)) + " / " + e.what();
        status_error_ = true;
    }

    std::size_t budget() const {
        const auto cap = (applet_ ? 6 : 48) * kMiB;
        if (!memory_total_) {
            return static_cast<std::size_t>(cap);
        }
        constexpr auto reserve = 32 * kMiB;
        return static_cast<std::size_t>(
            *memory_total_ > reserve ? std::min(cap, *memory_total_ - reserve) : 0);
    }

    static st::Config config() {
        st::Config result;
        result.context = 16;
        result.width = 32;
        result.heads = 4;
        result.hidden = 64;
        result.layers = 1;
        return result;
    }

    st::Model& model() {
        if (!model_) {
            if (st::Model::required_bytes(config()) > budget()) {
                throw std::runtime_error(
                    tr("Hold R when starting a title to enter Application Mode",
                       "Beim Start eines Titels R halten (Application Mode)"));
            }
            model_ = std::make_unique<st::Model>(config(), 23, budget());
            model_->set_linear_backend(gpu_.get());
            base_session_.cursor.dataset_id = data_.id;
            base_session_.cursor.validation_loss = validate();
        }
        return *model_;
    }

    void refresh_system() {
        last_probe_ = Clock::now();
        applet_ = appletGetAppletType() != AppletType_Application;
        u64 value;
        memory_total_.reset();
        memory_used_.reset();
        if (R_SUCCEEDED(svcGetInfo(&value, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0))) {
            memory_total_ = value;
        }
        if (R_SUCCEEDED(svcGetInfo(&value, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0))) {
            memory_used_ = value;
        }
        battery_.reset();
        temperature_.reset();
        u32 charge;
        if (power_service_ && R_SUCCEEDED(psmGetBatteryChargePercentage(&charge))) {
            battery_ = charge;
        }
        s32 degrees;
        if (thermal_service_ && R_SUCCEEDED(tsGetTemperature(TsLocation_External, &degrees))) {
            temperature_ = degrees;
        }
    }

    bool safe_to_train() {
        if (battery_ && *battery_ <= 15) {
            PsmChargerType charger;
            if (R_FAILED(psmGetChargerType(&charger)) || charger != PsmChargerType_EnoughPower) {
                message("Low battery. Connect power to continue.",
                        "Akku niedrig. Zum Fortsetzen Strom anschliessen.");
                return false;
            }
        }
        if (temperature_ && *temperature_ >= 75) {
            message("Console too warm. Allow it to cool before resuming.",
                    "Konsole zu warm. Vor dem Fortsetzen abkuehlen lassen.");
            return false;
        }
        return true;
    }

    float validate() const {
        const auto context = model_->config().context;
        const auto tokens = sequence(data_.validation, 0, context);
        return adapter_ ? adapter_->loss(tokens) : model_->loss(tokens);
    }

    void step() {
        auto& active = session();
        const auto context = model_->config().context;
        const auto start = Clock::now();
        const auto tokens =
            sequence(data_.train, static_cast<std::size_t>(active.cursor.position), context);
        const float loss = adapter_ ? adapter_->train(tokens, active.options)
                                    : model_->train(tokens, active.options);
        const auto seconds = std::chrono::duration<float>(Clock::now() - start).count();
        active.throughput = seconds > 0 ? static_cast<float>(context) / seconds : NAN;
        active.cursor.position = next_position(static_cast<std::size_t>(active.cursor.position),
                                               data_.train.size(), context);
        if (active.cursor.position == 0) {
            ++active.cursor.epoch;
        }
        active.dirty = true;
        if (active.history.size() == 100) {
            active.history.pop_front();
        }
        active.history.push_back(loss);
        const auto index = training_step();
        if (index % 8 == 0) {
            active.cursor.validation_loss = validate();
        }
        if (index % 256 == 0) {
            autosave();
        }
    }

    const char* checkpoint_path() const {
        return data_.imported ? kUserCheckpoint : kDemoCheckpoint;
    }
    const char* adapter_path() const { return data_.imported ? kUserAdapter : kDemoAdapter; }

    void save() {
        (void)mkdir(kHome, 0777);
        (void)mkdir(kCheckpointDir, 0777);
        auto& root = model();
        auto& active = session();
        if (adapter_) {
            st::save_adapter(adapter_path(), *adapter_, active.options, active.cursor);
        } else {
            st::save_checkpoint(checkpoint_path(), root, active.options, active.cursor);
        }
        active.dirty = false;
    }

    void verify_cursor(const st::CheckpointCursor& cursor, const st::Config& shape) const {
        if (shape.vocab != 256 || cursor.dataset_id != data_.id ||
            data_.validation.size() <= shape.context || data_.train.size() <= shape.context ||
            cursor.position >= data_.train.size() - shape.context) {
            throw std::runtime_error(tr("Checkpoint and dataset do not match",
                                        "Checkpoint und Datensatz passen nicht zusammen"));
        }
    }

    void restore_session(const st::Options& options, const st::CheckpointCursor& cursor) {
        auto& active = session();
        active = {};
        active.options = options;
        active.cursor = cursor;
        running_ = false;
    }

    bool load() {
        if (session().dirty) {
            throw std::runtime_error(tr("Save the current training session before loading",
                                        "Training vor dem Laden speichern"));
        }
        if (adapter_) {
            auto loaded = st::load_adapter(adapter_path(), *model_, budget());
            verify_cursor(loaded.cursor, model_->config());
            adapter_ = std::make_unique<st::Adapter>(std::move(loaded.adapter));
            restore_session(loaded.options, loaded.cursor);
            return loaded.recovered;
        }
        auto loaded = st::load_checkpoint(checkpoint_path(), budget());
        verify_cursor(loaded.cursor, loaded.model.config());
        model_ = std::make_unique<st::Model>(std::move(loaded.model));
        model_->set_linear_backend(gpu_.get());
        restore_session(loaded.options, loaded.cursor);
        return loaded.recovered;
    }

    void switch_data() {
        auto replacement = data_.imported ? demo() : import_txt(config().context);
        if (session().dirty) {
            save();
        }
        data_ = std::move(replacement);
        adapter_.reset();
        model_.reset();
        adapter_session_ = {};
        base_session_ = {};
        running_ = false;
        message("Dataset opened. Start a model or load its saved checkpoint.",
                "Datensatz geoeffnet. Training starten oder Stand laden.");
    }

    std::optional<std::string> input(const char* header, const char* initial,
                                     u32 max_length) const {
        SwkbdConfig keyboard{};
        if (R_FAILED(swkbdCreate(&keyboard, 0))) {
            throw std::runtime_error(
                tr("System keyboard unavailable", "Systemtastatur nicht verfuegbar"));
        }
        swkbdConfigMakePresetDefault(&keyboard);
        swkbdConfigSetHeaderText(&keyboard, header);
        swkbdConfigSetInitialText(&keyboard, initial);
        swkbdConfigSetStringLenMin(&keyboard, 1);
        swkbdConfigSetStringLenMax(&keyboard, max_length);
        std::array<char, 257> buffer{};
        const Result result = swkbdShow(&keyboard, buffer.data(), buffer.size());
        swkbdClose(&keyboard);
        if (R_SUCCEEDED(result) && buffer[0] != '\0') {
            return std::string(buffer.data());
        }
        return std::nullopt;
    }

    void generate() {
        running_ = false;
        auto& current = model();
        if (const auto text =
                input(tr("Generate a text sample", "Textprobe generieren"), "The blue train", 64)) {
            const auto prompt = byte_tokens(*text);
            const auto tokens =
                adapter_ ? adapter_->generate(prompt, 64) : current.generate(prompt, 64);
            modal_text_ = sample_text(tokens);
            modal_title_ = tr("Generated sample", "Generierte Textprobe");
            model_modal_ = false;
            modal_ = true;
        }
    }

    void self_test() {
        running_ = false;
        st::Config test_config = config();
        test_config.context = 7;
        test_config.width = 16;
        test_config.hidden = 32;
        st::Model test(test_config, 19, budget());
        auto tokens = byte_tokens("abababab");
        const float before = test.loss(tokens);
        const auto initial = test.state().weights;
        st::Options options;
        options.learning_rate = 0.01f;
        for (int i = 0; i < 24; ++i) {
            test.train(tokens, options);
        }
        const float after = test.loss(tokens);
        const auto result = test.generate(byte_tokens("ab"), 8);
        const bool passed = std::isfinite(before) && std::isfinite(after) && after < before &&
                            initial != test.state().weights && test.state().step == 24 &&
                            result.size() == 10;
        modal_title_ = passed ? tr("CPU self-test passed", "CPU-Selbsttest bestanden")
                              : tr("CPU self-test failed", "CPU-Selbsttest fehlgeschlagen");
        modal_text_ = std::string("Loss ") + number(before) + " -> " + number(after) + "  /  " +
                      sample_text(result);
        model_modal_ = false;
        modal_ = true;
    }

    void toggle_gpu() {
        running_ = false;
        if (gpu_) {
            if (model_) {
                model_->set_linear_backend(nullptr);
            }
            gpu_.reset();
            message("CPU backend selected", "CPU-Backend ausgewaehlt");
            return;
        }
        if (!romfs_ready_) {
            romfs_ready_ = R_SUCCEEDED(romfsInit());
        }
        if (romfs_ready_) {
            gpu_ = st::make_deko_backend();
        }
        if (model_) {
            model_->set_linear_backend(gpu_.get());
        }
        if (gpu_) {
            message("GPU probe passed. CPU fallback enabled.",
                    "GPU-Test bestanden. CPU-Fallback aktiv.");
        } else {
            message("GPU probe unavailable or failed. Using CPU.",
                    "GPU-Test nicht verfuegbar oder fehlgeschlagen. CPU aktiv.");
        }
    }

    void model_details() {
        running_ = false;
        const auto shape = model_ ? model_->config() : config();
        modal_title_ = tr("Model details", "Modelldetails");
        modal_text_ = std::string("FP32 Transformer / ") +
                      std::to_string(st::Model::parameter_count(shape)) +
                      tr(" parameters / ", " Parameter / ") + std::to_string(shape.context) +
                      tr(" context / ", " Kontext / ") + std::to_string(shape.width) +
                      tr(" width / ", " Breite / ") + std::to_string(shape.layers) +
                      tr(" layers / ", " Schichten / ") + std::to_string(shape.heads) +
                      tr(" heads / ", " Koepfe / ") +
                      std::to_string((st::Model::required_bytes(shape) + 1023) / 1024) +
                      tr(" KiB estimated", " KiB geschaetzt");
        model_modal_ = true;
        modal_ = true;
    }

    void create_model(bool nano) {
        modal_ = false;
        if (adapter_) {
            throw std::runtime_error(
                tr("Exit LoRA mode before creating a model", "Vor dem Erstellen LoRA beenden"));
        }
        st::Config shape = config();
        std::uint32_t seed = 23;
        if (nano) {
            shape.context = 32;
            shape.width = 64;
            shape.hidden = 128;
            shape.layers = 2;
        } else {
            const auto text = input(tr("Context Width Heads Hidden Layers Seed",
                                       "Kontext Breite Koepfe FFN Schichten Seed"),
                                    "16 32 4 64 1 23", 48);
            if (!text) {
                return;
            }
            const auto values = model_fields(*text);
            shape.context = values[0];
            shape.width = values[1];
            shape.heads = values[2];
            shape.hidden = values[3];
            shape.layers = values[4];
            seed = values[5];
        }
        if (shape.context > kMaxContext || shape.context >= data_.validation.size() ||
            shape.context >= data_.train.size() || shape.width > 128 || shape.layers > 4 ||
            shape.hidden > 512 || shape.heads > 8) {
            throw std::runtime_error(
                tr("Use context <=64, width <=128, heads <=8, FFN <=512, and layers <=4",
                   "Kontext <=64, Breite <=128, Koepfe <=8, FFN <=512, Schichten <=4"));
        }
        auto replacement = std::make_unique<st::Model>(shape, seed, budget());
        replacement->set_linear_backend(gpu_.get());
        const float initial_loss = replacement->loss(sequence(data_.validation, 0, shape.context));
        if (session().dirty) {
            save();
        }
        model_ = std::move(replacement);
        base_session_ = {};
        base_session_.cursor.dataset_id = data_.id;
        base_session_.cursor.validation_loss = initial_loss;
        message("Model created. Select Start to train.", "Modell erstellt. Mit Start trainieren.");
    }

    void toggle_adapter() {
        running_ = false;
        if (session().dirty) {
            save();
        }
        if (adapter_) {
            adapter_.reset();
            adapter_session_ = {};
            message("Base training selected", "Basistraining ausgewaehlt");
            return;
        }
        if (!model_ || model_->state().step == 0) {
            throw std::runtime_error(tr("Train or load a native base checkpoint first",
                                        "Zuerst ein Basismodell trainieren oder laden"));
        }
        st::AdapterConfig options;
        adapter_ = std::make_unique<st::Adapter>(*model_, options, 29, budget());
        adapter_session_ = {};
        adapter_session_.cursor.dataset_id = data_.id;
        adapter_session_.options.learning_rate = 0.005f;
        adapter_session_.cursor.validation_loss = validate();
        message("LoRA rank 4 / output head. Base frozen. Start or load adapter.",
                "LoRA-Rang 4 / Ausgabekopf. Basis fixiert. Adapter starten oder laden.");
    }

    void run_action(int index) {
        try {
            switch (index) {
            case 0:
                if (running_) {
                    running_ = false;
                    message("Training paused", "Training pausiert");
                } else if (safe_to_train()) {
                    (void)model();
                    running_ = true;
                    message("Training in progress", "Training laeuft");
                }
                break;
            case 1:
                save();
                message("Checkpoint saved", "Checkpoint gespeichert");
                break;
            case 2:
                if (load()) {
                    message("Previous checkpoint recovered. Select Start to resume.",
                            "Vorheriger Stand gerettet. Mit Start fortsetzen.");
                } else {
                    message("Checkpoint restored. Select Start to resume.",
                            "Checkpoint geladen. Mit Start fortsetzen.");
                }
                break;
            case 3:
                switch_data();
                break;
            case 4:
                generate();
                break;
            case 5:
                self_test();
                break;
            case 6:
                toggle_gpu();
                break;
            case 7:
                german_ = !german_;
                message("English selected", "Deutsch ausgewaehlt");
                break;
            case 8:
                model_details();
                break;
            case 9:
                toggle_adapter();
                break;
            }
        } catch (const std::exception& e) {
            error("Operation failed", "Vorgang fehlgeschlagen", e);
        }
    }

    void draw_history(const Canvas& canvas) const {
        const auto& history = session().history;
        for (const int height : {225, 270, 315, 360, 405}) {
            canvas.fill({66, height, 689, 1}, rule);
        }
        if (history.empty()) {
            canvas.text(144, 300,
                        tr("Start training to see measured loss",
                           "Training starten, um den Loss zu messen"),
                        2, secondary);
            return;
        }
        const auto limits = std::minmax_element(history.begin(), history.end());
        const float high = *limits.second;
        const float low = *limits.first;
        const float range = std::max(high - low, 0.001f);
        int x = 68;
        int y = 404 - static_cast<int>(180 * (history.front() - low) / range);
        for (std::size_t i = 1; i < history.size(); ++i) {
            const int next_x = 68 + static_cast<int>(684 * i / (history.size() - 1));
            const int next_y = 404 - static_cast<int>(180 * (history[i] - low) / range);
            canvas.line(x, y, next_x, next_y, accent);
            x = next_x;
            y = next_y;
        }
        canvas.fill({x - 2, y - 2, 5, 5}, accent);
        canvas.text(68, 432, std::string(tr("Latest ", "Aktuell ")) + number(history.back()), 2,
                    accent);
        canvas.text(400, 432, "Min " + number(low) + "  /  Max " + number(high), 2, secondary);
    }

    static void render_stat(const Canvas& canvas, int y, const char* label,
                            std::string_view value) {
        canvas.text(817, y, label, 2, secondary);
        canvas.text(1037, y, value.substr(0, 15), 2, foreground);
    }

    bool power_service_;
    bool thermal_service_;
    bool romfs_ready_ = false;
    bool applet_ = true;
    bool german_ = false;
    bool running_ = false;
    bool dirty_ = false;
    bool status_error_ = false;
    bool modal_ = false;
    bool model_modal_ = false;
    int selection_ = 0;
    Data data_ = demo();
    std::unique_ptr<st::LinearBackend> gpu_;
    std::unique_ptr<st::Model> model_;
    std::unique_ptr<st::Adapter> adapter_;
    Session base_session_;
    Session adapter_session_;
    Clock::time_point last_probe_{};
    std::optional<u64> memory_total_;
    std::optional<u64> memory_used_;
    std::optional<u32> battery_;
    std::optional<s32> temperature_;
    std::string status_ = "Bundled demo ready. Import SD text from datasets/train.txt.";
    std::string modal_title_;
    std::string modal_text_;
};

} // namespace

int main() {
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad{};
    padInitializeDefault(&pad);
    hidInitializeTouchScreen();

    Framebuffer framebuffer{};
    Result result = framebufferCreate(&framebuffer, nwindowGetDefault(), kScreenWidth,
                                      kScreenHeight, PIXEL_FORMAT_RGBA_8888, 2);
    if (R_SUCCEEDED(result)) {
        result = framebufferMakeLinear(&framebuffer);
    }
    if (R_FAILED(result)) {
        framebufferClose(&framebuffer);
        consoleInit(nullptr);
        std::printf(
            "SwitchTrain NX\nCould not initialize the display (0x%08x).\nPress + to exit.\n",
            result);
        while (appletMainLoop()) {
            padUpdate(&pad);
            if ((padGetButtonsDown(&pad) & HidNpadButton_Plus) != 0) {
                break;
            }
            consoleUpdate(nullptr);
        }
        consoleExit(nullptr);
        return 1;
    }

    const bool power_service = R_SUCCEEDED(psmInitialize());
    const bool thermal_service = R_SUCCEEDED(tsInitialize());
    {
        Studio app(power_service, thermal_service);
        bool touching = false;
        while (appletMainLoop()) {
            padUpdate(&pad);
            const u64 buttons = padGetButtonsDown(&pad);
            if ((buttons & HidNpadButton_Plus) != 0) {
                break;
            }
            HidTouchScreenState touchscreen{};
            const bool active =
                hidGetTouchScreenStates(&touchscreen, 1) != 0 && touchscreen.count > 0;
            int touch_action = -1;
            if (active && !touching) {
                touch_action = hit_action(static_cast<int>(touchscreen.touches[0].x),
                                          static_cast<int>(touchscreen.touches[0].y));
            }
            touching = active;
            app.frame(buttons, touch_action);
            u32 stride = 0;
            auto* pixels = static_cast<Color*>(framebufferBegin(&framebuffer, &stride));
            if (!pixels) {
                break;
            }
            app.draw({pixels, static_cast<int>(stride / sizeof(Color))});
            framebufferEnd(&framebuffer);
        }
        app.autosave();
    }
    if (thermal_service) {
        tsExit();
    }
    if (power_service) {
        psmExit();
    }
    framebufferClose(&framebuffer);
    return 0;
}
