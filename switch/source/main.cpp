#include "canvas.hpp"
#include "release_checks.hpp"
#include "st/checkpoint.hpp"
#include "st/dataset.hpp"
#include "st/deko.hpp"
#include "st/train.hpp"
#include "workflow.hpp"

#include <switch.h>
#include <sys/stat.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <deque>
#include <dirent.h>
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
constexpr char kDatasetDir[] = "sdmc:/switch/SwitchTrainNX/datasets";
constexpr char kCheckpointDir[] = "sdmc:/switch/SwitchTrainNX/checkpoints";
constexpr char kDemoCheckpoint[] = "sdmc:/switch/SwitchTrainNX/checkpoints/demo.stnx";
constexpr char kUserCheckpoint[] = "sdmc:/switch/SwitchTrainNX/checkpoints/txt.stnx";
constexpr char kDemoAdapter[] = "sdmc:/switch/SwitchTrainNX/checkpoints/demo.stna";
constexpr char kUserAdapter[] = "sdmc:/switch/SwitchTrainNX/checkpoints/txt.stna";
constexpr char kConfigDir[] = "sdmc:/switch/SwitchTrainNX/config";
constexpr char kExportDir[] = "sdmc:/switch/SwitchTrainNX/exports";
constexpr char kPreferences[] = "sdmc:/switch/SwitchTrainNX/config/studio.txt";
constexpr char kRecentProject[] = "sdmc:/switch/SwitchTrainNX/config/recent.txt";
constexpr char kPromptLibrary[] = "sdmc:/switch/SwitchTrainNX/config/prompts.txt";
constexpr std::uint64_t kMiB = 1024 * 1024;
constexpr int kMaxContext = 64;

struct Data {
    st::Dataset corpus;
    std::string train_path;
    std::string validation_path;
    st::DatasetOptions options;

    bool imported() const { return !train_path.empty(); }
    std::uint64_t id() const { return corpus.id(); }
};

struct Session {
    st::CheckpointCursor cursor;
    st::Options options;
    std::deque<float> history;
    std::deque<std::pair<std::uint64_t, float>> validation_history;
    RunState run;
    std::optional<float> saved_best;
    float throughput = NAN;
    float step_seconds = NAN;
    bool dirty = false;
};

enum class Dialog { None, Message, Models, Settings, Generation, Projects, Recovery, Datasets, Diagnostics, Adapters };

std::optional<std::string> read_text_file(const std::string& path, std::size_t limit = 8192) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (!file || size < 0 || size > static_cast<std::streamoff>(limit)) {
        return std::nullopt;
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    file.seekg(0);
    return file.read(text.data(), size) ? std::optional(std::move(text)) : std::nullopt;
}

void write_text_file(const std::string& path, std::string_view text) {
    const auto temp = path + ".tmp";
    std::ofstream file(temp, std::ios::binary | std::ios::trunc);
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    file.flush();
    file.close();
    if (!file) {
        (void)std::remove(temp.c_str());
        throw std::runtime_error("SD write failed");
    }
    if (std::rename(temp.c_str(), path.c_str()) == 0) {
        return;
    }
    const auto backup = path + ".prev";
    if (errno == EEXIST || errno == ENOTEMPTY) {
        (void)std::remove(backup.c_str());
        if (std::rename(path.c_str(), backup.c_str()) == 0) {
            if (std::rename(temp.c_str(), path.c_str()) == 0) {
                return;
            }
            (void)std::rename(backup.c_str(), path.c_str());
        }
    }
    (void)std::remove(temp.c_str());
    throw std::runtime_error("SD rename failed");
}

void ensure_storage() {
    (void)mkdir(kHome, 0777);
    (void)mkdir(kCheckpointDir, 0777);
    (void)mkdir(kConfigDir, 0777);
    (void)mkdir(kExportDir, 0777);
}

void log_training_error(std::string_view message) {
    (void)mkdir(kHome, 0777);
    (void)mkdir("sdmc:/switch/SwitchTrainNX/logs", 0777);
    std::ofstream log("sdmc:/switch/SwitchTrainNX/logs/training.log",
                      std::ios::binary | std::ios::app);
    const std::time_t now = std::time(nullptr);
    char stamp[32]{};
    if (std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S ", std::localtime(&now)) == 0) {
        stamp[0] = '\0';
    }
    log << stamp << std::string_view(message).substr(0, 300) << '\n';
}

Data demo() {
    std::string train;
    for (int i = 0; i < 12; ++i) {
        train += "The blue train rolls at dawn. The night train returns at dusk.\n";
        train += "The blue train carries letters. The night train carries lanterns.\n";
    }
    std::string validation =
        "The blue train rolls by the river. The night train returns to the station.\n"
        "The blue train carries passengers. The night train carries supplies.\n";
    return {st::Dataset::from_text(std::move(train), std::move(validation)), {}, {}, {}};
}

Data open_data(std::string train_path, std::string validation_path = {},
               st::DatasetOptions options = {}) {
    if (train_path.empty()) {
        return demo();
    }
    const auto valid = [](std::string_view path) {
        return path.substr(0, 6) == "sdmc:/" && path.find('\n') == std::string_view::npos &&
               path.find('\r') == std::string_view::npos && path.find("..") == std::string_view::npos;
    };
    if (!valid(train_path) || (!validation_path.empty() && !valid(validation_path))) {
        throw std::runtime_error("Use full sdmc:/ dataset paths without parent segments");
    }
    if (options.format != st::DatasetFormat::Text) {
        ensure_storage();
        (void)mkdir("sdmc:/switch/SwitchTrainNX/cache", 0777);
        options.cache_path = std::string("sdmc:/switch/SwitchTrainNX/cache/") +
                             std::to_string(dataset_id(train_path, validation_path)) + ".tokens";
    }
    auto corpus = st::Dataset::open(train_path, validation_path, options);
    return {std::move(corpus), std::move(train_path), std::move(validation_path), std::move(options)};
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
    std::string bytes;
    for (auto token : tokens) {
        if (token == 9 || token == 13) {
            bytes += ' ';
        } else {
            bytes += token == 10 || (token >= 32 && token <= 255) ? static_cast<char>(token) : '?';
        }
    }
    std::string result;
    std::string_view remaining(bytes);
    while (!remaining.empty()) {
        const auto before = remaining;
        const auto code = take_glyph(remaining);
        if (code == U'?') {
            result += '?';
        } else {
            result += before.substr(0, before.size() - remaining.size());
        }
    }
    return result;
}

class Studio {
  public:
    Studio(bool power_service, bool thermal_service)
        : power_service_(power_service), thermal_service_(thermal_service) {
        refresh_system();
        if (const auto text = read_text_file(kPreferences)) {
            preferences_ = read_preferences(*text).value_or(Preferences{});
        }
        if (const auto text = read_text_file(kPromptLibrary)) {
            auto source = fields(*text);
            std::string prompt;
            while (prompts_.size() < 5 && std::getline(source, prompt)) {
                if (!prompt.empty() && prompt.size() <= 256 && valid_utf8(prompt)) {
                    prompts_.push_back(std::move(prompt));
                }
            }
        }
        offer_recovery();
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
        if (!preferences_.touch) {
            touch_action = -1;
        }
        if (dialog_ != Dialog::None) {
            try {
                dialog_frame(buttons, touch_action);
            } catch (const std::exception& e) {
                error("Operation failed", "Vorgang fehlgeschlagen", e);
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
        if ((buttons & HidNpadButton_Minus) != 0 && dialog_ == Dialog::None) {
            show_projects();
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
                log_training_error(e.what());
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
        render_stat(canvas, 286, tr("LR / Batch", "Lernrate / Batch"),
                    number(effective_learning_rate(), 4) + " / " + std::to_string(active.run.plan.batch));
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
        render_stat(canvas, 416, tr("Goal / remaining", "Ziel / Restzeit"), remaining());

        const std::array<std::string_view, kActionCount> labels{
            running_ ? tr("Pause training", "Pausieren") : tr("Start / Resume", "Start / Weiter"),
            tr("Save checkpoint", "Stand speichern"),
            tr("Load checkpoint", "Stand laden"),
            tr("Datasets", "Datensätze"),
            tr("Generate text", "Text generieren"),
            tr("CPU self-test", "CPU-Selbsttest"),
            gpu_ ? tr("Use CPU", "CPU verwenden") : tr("Try GPU backend", "GPU testen"),
            tr("Settings", "Einstellungen"),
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
            tr("[A] Select    [B] Stop training    [-] Projects    [+] Exit",
               "[A] Wählen    [B] Training stoppen    [-] Projekte    [+] Beenden"),
            2, foreground);

        if (dialog_ != Dialog::None) {
            canvas.box({115, 177, 1050, 382}, panel, accent);
            canvas.text(141, 200, modal_title_, 3, accent);
            draw_lines(canvas, 141, 247, modal_text_, 81, 10);
            draw_lines(canvas, 141, 508, dialog_hints(), 81, 2);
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
    const char* tr(const char* en, const char* de) const { return preferences_.german ? de : en; }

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
        return model_memory_budget(applet_, memory_total_, static_cast<bool>(gpu_));
    }

    std::size_t replacement_budget() const {
        std::size_t live = model_ ? 3 * sizeof(float) * model_->state().weights.size() : 0;
        if (adapter_) {
            live += 3 * sizeof(float) * adapter_->state().weights.size();
        }
        return budget() > live ? budget() - live : 0;
    }

    float effective_learning_rate() const {
        const auto& active = session();
        return st::scheduled_learning_rate(active.options.learning_rate, training_step(),
                                           active.run.plan.schedule);
    }

    std::string remaining() const {
        const auto& active = session();
        const auto& plan = active.run.plan;
        if (plan.target == 0) {
            return "--";
        }
        const auto progress = goal_progress(plan, training_step(), active.cursor.epoch, active.run.tokens);
        const auto percent = std::to_string(static_cast<unsigned>(progress * 100.0)) + "%";
        if (!std::isfinite(active.step_seconds) || !model_) {
            return percent + " / --";
        }
        const auto context = model_->config().context;
        double steps = static_cast<double>(plan.target) * (1.0 - progress);
        if (plan.goal == Goal::Tokens) {
            steps /= static_cast<double>(context) * plan.batch;
        } else if (plan.goal == Goal::Epochs) {
            const auto left = steps * static_cast<double>(data_.corpus.train_bytes() - context) -
                              static_cast<double>(active.cursor.position);
            steps = std::max(0.0, left) / (static_cast<double>(context) * plan.batch);
        }
        const auto seconds = std::ceil(steps) * active.step_seconds;
        return percent + " / " + (seconds >= 60 ? number(static_cast<float>(seconds / 60), 0) + "m"
                                                  : number(static_cast<float>(seconds), 0) + "s");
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
            base_session_.cursor.dataset_id = data_.id();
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
        return validate_on(*model_, data_, adapter_.get(), context);
    }

    static float validate_on(const st::Model& model, const Data& data, const st::Adapter* adapter,
                             std::size_t context) {
        double weighted_loss = 0;
        std::size_t total = 0;
        for (const auto& window : data.corpus.validation_windows(context)) {
            const auto count = window.target_mask.empty()
                                   ? window.tokens.size() - 1
                                   : static_cast<std::size_t>(std::count(window.target_mask.begin(),
                                                                          window.target_mask.end(), 1));
            if (count == 0) {
                continue;
            }
            const auto loss = adapter ? adapter->loss(window.tokens, window.target_mask)
                                      : model.loss(window.tokens, window.target_mask);
            weighted_loss += static_cast<double>(loss) * static_cast<double>(count);
            total += count;
        }
        if (total == 0) {
            throw std::runtime_error("Validation has no supervised targets for this context");
        }
        return static_cast<float>(weighted_loss / static_cast<double>(total));
    }

    void step() {
        auto& active = session();
        const auto context = model_->config().context;
        const auto start = Clock::now();
        auto cursor = active.cursor;
        std::vector<std::vector<std::uint16_t>> sequences;
        std::vector<std::vector<std::uint8_t>> masks;
        sequences.reserve(active.run.plan.batch);
        masks.reserve(active.run.plan.batch);
        std::size_t supervised = 0;
        for (unsigned i = 0; i < active.run.plan.batch; ++i) {
            auto window = data_.corpus.training_window(static_cast<std::size_t>(cursor.position), context, cursor.epoch);
            supervised += window.target_mask.empty() ? window.tokens.size() - 1 :
                          static_cast<std::size_t>(std::count(window.target_mask.begin(), window.target_mask.end(), 1));
            sequences.push_back(std::move(window.tokens));
            masks.push_back(std::move(window.target_mask));
            cursor.position = data_.corpus.next_position(static_cast<std::size_t>(cursor.position), context);
            if (cursor.position == 0) {
                ++cursor.epoch;
                if (active.run.plan.goal == Goal::Epochs && active.run.plan.target == cursor.epoch) {
                    break;
                }
            }
            if (active.run.plan.goal == Goal::Tokens && active.run.plan.target != 0 &&
                active.run.tokens + supervised >= active.run.plan.target) {
                break;
            }
        }
        auto options = active.options;
        options.learning_rate = effective_learning_rate();
        if (supervised == 0) {
            active.cursor = cursor;
            return;
        }
        const float loss = adapter_ ? adapter_->train_batch(sequences, masks, options)
                                    : model_->train_batch(sequences, masks, options);
        const auto& metrics = adapter_ ? adapter_->last_training_metrics() : model_->last_training_metrics();
        const auto seconds = std::chrono::duration<float>(Clock::now() - start).count();
        active.throughput = seconds > 0 ? static_cast<float>(metrics.supervised_tokens) / seconds : NAN;
        active.step_seconds = std::isfinite(active.step_seconds) ? 0.9F * active.step_seconds + 0.1F * seconds : seconds;
        active.run.tokens += metrics.supervised_tokens;
        active.cursor = cursor;
        active.dirty = true;
        if (active.history.size() == 100) {
            active.history.pop_front();
        }
        active.history.push_back(loss);
        const auto index = training_step();
        const bool at_goal = goal_reached(active.run.plan, index, active.cursor.epoch, active.run.tokens);
        if (index % 8 == 0 || at_goal) {
            const float validation = validate();
            active.cursor.validation_loss = validation;
            active.validation_history.emplace_back(index, validation);
            while (!active.validation_history.empty() &&
                   index - active.validation_history.front().first >= active.history.size()) {
                active.validation_history.pop_front();
            }
            active.run.validation.observe(validation, active.run.plan.min_delta);
            if (!active.saved_best || validation < *active.saved_best) {
                try {
                    write_checkpoint(true);
                    active.saved_best = validation;
                    auto metadata = output_fields();
                    metadata << active.cursor.dataset_id << ' ' << validation;
                    write_text_file((adapter_ ? adapter_path() : checkpoint_path()) + ".best-loss",
                                    metadata.str());
                } catch (const std::exception& e) {
                    error("Best checkpoint not saved", "Bester Stand nicht gespeichert", e);
                }
            }
        }
        const bool early_stop = active.run.plan.patience != 0 &&
                                active.run.validation.stale >= active.run.plan.patience;
        if (at_goal || early_stop) {
            running_ = false;
            if (at_goal) {
                message("Training goal reached. Saving the checkpoint.", "Trainingsziel erreicht. Stand wird gespeichert.");
            } else {
                message("Stopped: validation stopped improving. Saving.", "Validierung verbessert sich nicht mehr. Stand wird gespeichert.");
            }
        }
        if (index % 256 == 0 || at_goal || early_stop) {
            autosave();
        }
    }

    std::string checkpoint_path() const {
        return project_ == "default" ? (data_.imported() ? kUserCheckpoint : kDemoCheckpoint)
                                      : std::string(kCheckpointDir) + '/' + project_ + ".stnx";
    }

    std::string adapter_path() const {
        return project_ == "default" ? (data_.imported() ? kUserAdapter : kDemoAdapter)
                                      : std::string(kCheckpointDir) + '/' + project_ + ".stna";
    }

    static std::string tagged_path(std::string path, std::string_view tag) {
        path.insert(path.size() - 5, tag);
        return path;
    }

    std::string project_path(std::string_view project) const {
        return std::string(kConfigDir) + '/' + std::string(project) + ".project";
    }

    void write_recent() const {
        auto output = output_fields();
        const auto shape = model_->config();
        output << "STNX-PROJECT-2 " << project_ << ' ' << data_.imported() << ' '
               << static_cast<bool>(adapter_) << ' ' << training_step() << ' ' << shape.width << ' '
               << shape.layers << ' ' << session().cursor.validation_loss.value_or(-1.F) << ' '
               << std::quoted(data_.train_path) << ' ' << std::quoted(data_.validation_path) << ' '
               << static_cast<unsigned>(data_.options.format) << ' ' << std::quoted(data_.options.text_field)
               << ' ' << data_.options.shuffle_seed << ' ' << data_.options.deduplicate;
        write_text_file(project_path(project_), output.str());
        write_text_file(kRecentProject, output.str());
    }

    struct Recent {
        std::string project;
        bool imported = false;
        bool adapter = false;
        std::uint64_t step = 0;
        unsigned width = 0;
        unsigned layers = 0;
        float loss = -1;
        std::string train_path;
        std::string validation_path;
        st::DatasetOptions options;
    };

    static std::optional<Recent> read_recent(const std::string& path) {
        const auto text = read_text_file(path);
        if (!text) {
            return std::nullopt;
        }
        auto source = fields(*text);
        std::string magic;
        Recent value;
        if (!(source >> magic >> value.project >> value.imported >> value.adapter >> value.step >>
              value.width >> value.layers >> value.loss) ||
            !safe_project_name(value.project) ||
            !std::isfinite(value.loss)) {
            return std::nullopt;
        }
        if (magic == "STNX-PROJECT-2") {
            unsigned format;
            if (!(source >> std::quoted(value.train_path) >> std::quoted(value.validation_path) >>
                  format >> std::quoted(value.options.text_field) >> value.options.shuffle_seed >>
                  value.options.deduplicate) || format > 3 || value.imported == value.train_path.empty()) {
                return std::nullopt;
            }
            value.options.format = static_cast<st::DatasetFormat>(format);
        } else if (magic == "STNX-PROJECT-1" && value.imported) {
            value.train_path = kDataset;
        } else if (magic != "STNX-PROJECT-1") {
            return std::nullopt;
        }
        if (!at_end(source)) {
            return std::nullopt;
        }
        return value;
    }

    void offer_recovery() {
        if (const auto recent = read_recent(kRecentProject)) {
            modal_title_ = tr("Resume the last session?", "Letzte Sitzung fortsetzen?");
            modal_text_ = recent->project + " / " + (recent->imported ? "TXT" : "Demo") +
                          (recent->adapter ? " / LoRA" : " / FP32") + "\n" +
                          tr("Model width / layers: ", "Modellbreite / Schichten: ") +
                          std::to_string(recent->width) + " / " + std::to_string(recent->layers) +
                          "\n" + tr("Step / validation: ", "Schritt / Validierung: ") +
                          std::to_string(recent->step) + " / " +
                          (recent->loss >= 0 ? number(recent->loss) : "--");
            dialog_ = Dialog::Recovery;
            pending_recovery_ = recent;
        }
    }

    void open_project(const Recent& recent) {
        running_ = false;
        if (session().dirty) {
            save();
        }
        auto data = open_data(recent.train_path, recent.validation_path, recent.options);
        const auto path = recent.project == "default" ? (recent.imported ? kUserCheckpoint : kDemoCheckpoint)
                                                       : std::string(kCheckpointDir) + '/' + recent.project + ".stnx";
        auto loaded = st::load_checkpoint(path, replacement_budget());
        verify_data_cursor(data, loaded.cursor, loaded.model.config());
        auto replacement = std::make_unique<st::Model>(std::move(loaded.model));
        replacement->set_linear_backend(gpu_.get());
        std::optional<st::LoadedAdapter> adapted;
        const auto adapter_file = recent.project == "default" ? (recent.imported ? kUserAdapter : kDemoAdapter)
                                                               : std::string(kCheckpointDir) + '/' + recent.project + ".stna";
        if (recent.adapter) {
            adapted.emplace(st::load_adapter(adapter_file, *replacement, replacement_budget()));
            verify_data_cursor(data, adapted->cursor, replacement->config());
        }
        adapter_.reset();
        model_ = std::move(replacement);
        data_ = std::move(data);
        project_ = recent.project;
        restore_session(loaded.options, loaded.cursor, path);
        adapter_session_ = {};
        if (adapted) {
            adapter_ = std::make_unique<st::Adapter>(std::move(adapted->adapter));
            restore_session(adapted->options, adapted->cursor, adapter_file);
        }
        reset_generation();
        dialog_ = Dialog::None;
        message("Project restored. Start to continue training.", "Projekt geladen. Training mit Start fortsetzen.");
    }

    void write_checkpoint(bool best) {
        ensure_storage();
        auto& root = model();
        auto& active = session();
        auto path = adapter_ ? adapter_path() : checkpoint_path();
        if (best) {
            path = tagged_path(std::move(path), ".best");
        }
        if (adapter_) {
            st::save_adapter(path, *adapter_, active.options, active.cursor);
        } else {
            st::save_checkpoint(path, root, active.options, active.cursor);
        }
        write_text_file(path + ".run", write_run(active.run, active.cursor.dataset_id, training_step()));
    }

    void save() {
        write_checkpoint(false);
        session().dirty = false;
        write_recent();
    }

    void verify_data_cursor(const Data& data, const st::CheckpointCursor& cursor,
                            const st::Config& shape) const {
        if (shape.vocab != 256 || cursor.dataset_id != data.id() ||
            data.corpus.validation_bytes() <= shape.context || data.corpus.train_bytes() <= shape.context ||
            cursor.position >= data.corpus.train_bytes() - shape.context) {
            throw std::runtime_error(tr("Checkpoint and dataset do not match",
                                        "Checkpoint und Datensatz passen nicht zusammen"));
        }
    }

    void verify_cursor(const st::CheckpointCursor& cursor, const st::Config& shape) const {
        verify_data_cursor(data_, cursor, shape);
    }

    void restore_session(const st::Options& options, const st::CheckpointCursor& cursor,
                         const std::string& path) {
        auto& active = session();
        active = {};
        active.options = options;
        active.cursor = cursor;
        if (const auto text = read_text_file(path + ".run")) {
            const auto state = read_run(*text, cursor.dataset_id, training_step());
            if (state) {
                active.run = *state;
            }
        }
        if (const auto text = read_text_file(path + ".best-loss")) {
            float loss;
            std::uint64_t dataset;
            auto source = fields(*text);
            if (source >> dataset >> loss && at_end(source) && dataset == cursor.dataset_id &&
                std::isfinite(loss) && loss >= 0) {
                active.saved_best = loss;
            }
        }
        running_ = false;
    }

    bool load() {
        if (session().dirty) {
            throw std::runtime_error(tr("Save the current training session before loading",
                                        "Training vor dem Laden speichern"));
        }
        if (adapter_) {
            const auto path = adapter_path();
            auto loaded = st::load_adapter(path, *model_, replacement_budget());
            verify_cursor(loaded.cursor, model_->config());
            adapter_ = std::make_unique<st::Adapter>(std::move(loaded.adapter));
            restore_session(loaded.options, loaded.cursor, path);
            return loaded.recovered;
        }
        const auto path = checkpoint_path();
        auto loaded = st::load_checkpoint(path, replacement_budget());
        verify_cursor(loaded.cursor, loaded.model.config());
        model_ = std::make_unique<st::Model>(std::move(loaded.model));
        model_->set_linear_backend(gpu_.get());
        restore_session(loaded.options, loaded.cursor, path);
        return loaded.recovered;
    }

    void switch_data(Data replacement) {
        running_ = false;
        if (session().dirty) {
            save();
        }
        std::unique_ptr<st::Model> continued;
        if (continue_weights_) {
            if (!model_ || adapter_) {
                throw std::runtime_error("Load a trained base model before opening continued pretraining");
            }
            const auto context = model_->config().context;
            if (replacement.corpus.train_bytes() <= context || replacement.corpus.validation_bytes() <= context) {
                throw std::runtime_error("New corpus is shorter than the model context");
            }
            st::State weights;
            weights.weights = model_->state().weights;
            weights.first.resize(weights.weights.size());
            weights.second.resize(weights.weights.size());
            continued = std::make_unique<st::Model>(model_->config(), std::move(weights), replacement_budget());
            continued->set_linear_backend(gpu_.get());
        }
        data_ = std::move(replacement);
        if (!pending_project_.empty()) {
            project_ = std::exchange(pending_project_, {});
        }
        adapter_.reset();
        model_ = std::move(continued);
        adapter_session_ = {};
        base_session_ = {};
        reset_generation();
        dialog_ = Dialog::None;
        if (continue_weights_) {
            continue_weights_ = false;
            base_session_.cursor.dataset_id = data_.id();
            base_session_.cursor.validation_loss = validate();
            base_session_.dirty = true;
            edit_goal();
            show_settings();
            return;
        }
        if (project_wizard_) {
            project_wizard_ = false;
            wizard_goal_ = true;
            model_details();
            return;
        }
        message("Dataset opened. Start a model or load its saved checkpoint.",
                "Datensatz geoeffnet. Training starten oder Stand laden.");
    }

    void switch_data() { show_datasets(true); }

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

    static void draw_lines(const Canvas& canvas, int x, int y, std::string_view text, int width,
                           int rows) {
        for (int row = 0; row < rows && !text.empty(); ++row) {
            const auto before = text;
            int columns = 0;
            while (!text.empty() && text.front() != '\n' && columns < width) {
                (void)take_glyph(text);
                ++columns;
            }
            canvas.text(x, y + row * 24, before.substr(0, before.size() - text.size()), 2);
            if (!text.empty() && text.front() == '\n') {
                text.remove_prefix(1);
            }
        }
    }

    void save_preferences() const {
        ensure_storage();
        write_text_file(kPreferences, write_preferences(preferences_));
    }

    void show_settings() {
        running_ = false;
        const auto shape = model_ ? model_->config() : config();
        const auto& active = session();
        const auto& plan = active.run.plan;
        modal_title_ = tr("Studio settings", "Studio-Einstellungen");
        modal_text_ = tr("Project: ", "Projekt: ") + project_ + " / " +
                      (data_.imported() ? data_.train_path : "Demo") + '\n' +
                      tr("Params / context / batch: ", "Parameter / Kontext / Batch: ") +
                      std::to_string(st::Model::parameter_count(shape)) + " / " + std::to_string(shape.context) +
                      " / " + std::to_string(plan.batch) + '\n' +
                      tr("Effective learning rate: ", "Effektive Lernrate: ") + number(effective_learning_rate(), 6) +
                      "\n" + tr("Goal 0 step / 1 epoch / 2 tokens: ", "Ziel 0 Schritt / 1 Epoche / 2 Tokens: ") +
                      std::to_string(static_cast<unsigned>(plan.goal)) + " / " + std::to_string(plan.target) +
                      "\n" + tr("Expert 0 SGD / 1 Momentum / 2 Adam / 3 AdamW", "Experte 0 SGD / 1 Momentum / 2 Adam / 3 AdamW") +
                      "\n" + tr("Language: ", "Sprache: ") + tr("English", "Deutsch") +
                      " / Touch: " + (preferences_.touch ? tr("on", "an") : tr("off", "aus")) +
                      " / " + tr("validation curve: ", "Validierungskurve: ") +
                      (preferences_.show_validation ? tr("on", "an") : tr("off", "aus")) +
                      "\n" + tr("Sample: temperature / top-k / top-p / penalty / seed / length", "Sampling: Temperatur / Top-k / Top-p / Strafe / Seed / Länge") +
                      "\n" + write_sampling(preferences_);
        dialog_ = Dialog::Settings;
    }

    void edit_goal() {
        auto& active = session();
        const auto current = std::to_string(static_cast<unsigned>(active.run.plan.goal)) + " " +
                             std::to_string(active.run.plan.target);
        const auto text = input(tr("Goal type and total (0 disables goal)", "Zieltyp und Gesamtziel (0 deaktiviert)"),
                                current.c_str(), 40);
        if (text) {
            if (!read_goal(*text, active.run.plan)) {
                throw std::invalid_argument("Goal type must be 0, 1 or 2 with nonnegative total");
            }
            active.dirty = true;
        }
    }

    void edit_expert() {
        auto& active = session();
        const auto current = write_expert(active.options, active.run.plan);
        const auto text = input(tr("Opt LR Clip WD Batch Warmup Cosine Final Patience Delta",
                                   "Opt LR Clip WD Batch Warmup Kosinus Ende Geduld Delta"),
                                current.c_str(), 140);
        if (text) {
            if (!read_expert(*text, active.options, active.run.plan)) {
                throw std::invalid_argument("Invalid expert values. Batch must be 1 through 8.");
            }
            active.run.validation.stale = 0;
            active.dirty = true;
        }
    }

    void edit_sampling() {
        const auto current = write_sampling(preferences_);
        const auto text = input(tr("Temperature Top-k Top-p Penalty Seed Length",
                                   "Temperatur Top-k Top-p Strafe Seed Länge"), current.c_str(), 140);
        if (text) {
            if (!read_sampling(*text, preferences_)) {
                throw std::invalid_argument("Invalid sampling values");
            }
            save_preferences();
        }
    }

    void show_projects() {
        running_ = false;
        saved_projects_.clear();
        if (auto* dir = opendir(kConfigDir)) {
            while (const auto* entry = readdir(dir)) {
                const std::string_view filename(entry->d_name);
                if (filename.size() > 8 && filename.substr(filename.size() - 8) == ".project") {
                    saved_projects_.emplace_back(filename.substr(0, filename.size() - 8));
                }
            }
            closedir(dir);
        }
        std::sort(saved_projects_.begin(), saved_projects_.end());
        if (project_selection_ >= saved_projects_.size()) {
            project_selection_ = saved_projects_.empty() ? 0 : saved_projects_.size() - 1;
        }
        modal_title_ = tr("Training projects", "Trainingsprojekte");
        modal_text_ = tr("Current project: ", "Aktuelles Projekt: ") + project_ + "\n";
        if (saved_projects_.empty()) {
            modal_text_ += tr("No saved projects yet. Create one below.",
                              "Noch keine Projekte. Unten anlegen.");
        } else {
            const auto first = (project_selection_ / 8) * 8;
            for (auto index = first; index < std::min(saved_projects_.size(), first + 8); ++index) {
                modal_text_ += index == project_selection_ ? "> " : "  ";
                modal_text_ += saved_projects_[index] + '\n';
            }
        }
        modal_text_ +=
            std::string(tr("New project: name, data, model and training goal.",
                           "Neues Projekt: Name, Datensatz, Modell und Trainingsziel.")) +
            "\n" +
            std::string(tr("Continue weights: choose a new corpus with a fresh optimizer.",
                           "Gewichte fortsetzen: Neuer Datensatz und frischer Optimizer."));
        dialog_ = Dialog::Projects;
    }

    void begin_project(bool continued) {
        if (continued && (!model_ || adapter_ || model_->state().step == 0)) {
            throw std::runtime_error("Train or load a base model and exit LoRA first");
        }
        const auto name = input(tr("New project name (letters, digits, - or _)",
                                   "Projektname (Buchstaben, Ziffern, - oder _)"),
                                "", 32);
        if (!name) {
            return;
        }
        if (!safe_project_name(*name) || *name == "default" || *name == "demo" || *name == "txt" ||
            read_text_file(project_path(*name))) {
            throw std::invalid_argument("Use a unique project name with letters, digits, - or _");
        }
        pending_project_ = *name;
        continue_weights_ = continued;
        project_wizard_ = !continued;
        show_datasets(true);
    }

    void show_datasets(bool scan) {
        running_ = false;
        if (scan) {
            dataset_files_.clear();
            dataset_files_.emplace_back();
            if (auto* dir = opendir(kDatasetDir)) {
                while (const auto* entry = readdir(dir)) {
                    const std::string_view name(entry->d_name);
                    if ((name.size() > 4 && name.substr(name.size() - 4) == ".txt") ||
                        (name.size() > 6 && name.substr(name.size() - 6) == ".jsonl")) {
                        dataset_files_.emplace_back(name);
                    }
                    if (dataset_files_.size() == 128) {
                        break;
                    }
                }
                closedir(dir);
            }
            std::sort(dataset_files_.begin(), dataset_files_.end());
            dataset_index_ = 0;
        }
        modal_title_ = tr("Select dataset", "Datensatz auswählen");
        modal_text_.clear();
        const auto first = (dataset_index_ / 8) * 8;
        for (auto index = first; index < std::min(dataset_files_.size(), first + 8); ++index) {
            modal_text_ += index == dataset_index_ ? "> " : "  ";
            modal_text_ += dataset_files_[index].empty() ? tr("Bundled demo", "Mitgelieferte Demo") : dataset_files_[index];
            modal_text_ += '\n';
        }
        dialog_ = Dialog::Datasets;
    }

    void choose_dataset(bool advanced) {
        const auto& name = dataset_files_[dataset_index_];
        auto path = name.empty() ? std::string{} : std::string(kDatasetDir) + '/' + name;
        auto validation = std::string{};
        st::DatasetOptions options;
        if (path.size() > 6 && path.substr(path.size() - 6) == ".jsonl") {
            options.format = st::DatasetFormat::JsonlText;
        }
        if (advanced) {
            const auto chosen = input(tr("Training SD path", "SD-Pfad für Trainingsdatei"), path.empty() ? kDataset : path.c_str(), 240);
            if (!chosen) {
                return;
            }
            path = *chosen;
            const auto valid_path = input(tr("Validation SD path or - for split", "SD-Validierungsdatei oder - für Aufteilung"), "-", 240);
            if (!valid_path) {
                return;
            }
            validation = *valid_path == "-" ? "" : *valid_path;
            const auto format = input(tr("Format 0 TXT 1 JSONL 2 Q-A 3 Chat / Field / Seed / Dedupe", "Format 0 TXT 1 JSONL 2 Frage-Antwort 3 Chat / Feld / Seed / Duplikate"), "0 text 0 1", 80);
            if (!format) {
                return;
            }
            auto source = fields(*format);
            unsigned number;
            if (!(source >> number >> options.text_field >> options.shuffle_seed >> options.deduplicate) ||
                !at_end(source) || number > 3) {
                throw std::invalid_argument("Expected format, text field, seed and 0 or 1 for deduplication");
            }
            options.format = static_cast<st::DatasetFormat>(number);
        }
        switch_data(open_data(std::move(path), std::move(validation), options));
    }

    void dataset_details() {
        const auto& stats = data_.corpus.stats();
        modal_title_ = tr("Current dataset", "Aktueller Datensatz");
        modal_text_ = (data_.imported() ? data_.train_path : "Demo") + "\n" +
                      tr("Source bytes / text bytes / codepoints: ", "Quelldatei-Bytes / Text-Bytes / Zeichen: ") +
                      std::to_string(stats.file_bytes) + " / " + std::to_string(stats.text_bytes) + " / " +
                      std::to_string(stats.codepoints) + "\n" +
                      tr("Unusual / duplicates / rejected lines: ", "Ungewöhnlich / Duplikate / verworfene Zeilen: ") +
                      std::to_string(stats.unusual_characters) + " / " + std::to_string(stats.duplicates) + " / " +
                      std::to_string(stats.rejected_lines) + "\n";
        if (!stats.issues.empty()) {
            modal_text_ += tr("First rejected line: ", "Erste verworfene Zeile: ") +
                           std::to_string(stats.issues.front().line) + " / " + stats.issues.front().message + '\n';
        }
        modal_text_ += "\n" + stats.preview.substr(0, 330);
        dialog_ = Dialog::Message;
    }

    void reset_generation() {
        generation_.reset();
        comparison_.reset();
        comparison_model_.reset();
        chat_history_.clear();
        generated_ = 0;
        comparison_generated_ = 0;
        generation_running_ = false;
    }

    void generate() {
        running_ = false;
        (void)model();
        generation_running_ = false;
        show_generation();
    }

    void show_generation() {
        modal_title_ = tr("Text playground", "Text-Playground");
        modal_text_ = tr("Saved prompt: ", "Gespeicherter Prompt: ") +
                      (prompts_.empty() ? std::string("The blue train") : prompts_[prompt_index_]) + '\n';
        if (generation_) {
            modal_text_ += tr("Prompt: ", "Eingabe: ") + last_prompt_ + '\n';
            const auto& tokens = generation_->tokens();
            const std::vector<std::uint16_t> tail(tokens.end() - static_cast<std::ptrdiff_t>(generated_), tokens.end());
            if (comparison_) {
                const auto& baseline = comparison_->tokens();
                const std::vector<std::uint16_t> baseline_tail(
                    baseline.end() - static_cast<std::ptrdiff_t>(comparison_generated_), baseline.end());
                modal_text_ += comparison_label_ + ": " + sample_text(baseline_tail) + '\n';
            }
            modal_text_ += tr("Active: ", "Aktiv: ") + sample_text(tail) + '\n';
        }
        const auto count = generation_ ? generation_->tokens().size() : chat_history_.size();
        modal_text_ += tr("Context free / generated: ", "Kontext frei / generiert: ") +
                       std::to_string(model_->config().context - std::min<std::size_t>(model_->config().context, count)) +
                       " / " + std::to_string(generated_) + '\n';
        if (generation_running_) {
            modal_text_ += tr("Generating... B cancels.", "Generiert... B bricht ab.");
        }
        dialog_ = Dialog::Generation;
    }

    void save_prompt(std::string text) {
        for (auto& ch : text) {
            if (ch == '\n' || ch == '\r') {
                ch = ' ';
            }
        }
        prompts_.erase(std::remove(prompts_.begin(), prompts_.end(), text), prompts_.end());
        prompts_.push_front(std::move(text));
        if (prompts_.size() > 5) {
            prompts_.pop_back();
        }
        prompt_index_ = 0;
        std::string output;
        for (const auto& saved : prompts_) {
            output += saved + '\n';
        }
        ensure_storage();
        write_text_file(kPromptLibrary, output);
    }

    void start_generation(bool chat, bool compare, bool base) {
        const auto selected = prompts_.empty() ? std::string("The blue train") : prompts_[prompt_index_];
        const auto prompt = input(tr("Prompt", "Eingabe"), selected.c_str(), 64);
        if (!prompt) {
            return;
        }
        last_prompt_ = *prompt;
        try {
            save_prompt(*prompt);
        } catch (const std::exception& e) {
            error("Prompt library not saved", "Prompt-Bibliothek nicht gespeichert", e);
        }
        auto prompt_tokens = byte_tokens(chat ? "\nUser: " + *prompt + "\nAssistant: " : *prompt);
        if (chat && !chat_history_.empty()) {
            prompt_tokens.insert(prompt_tokens.begin(), chat_history_.begin(), chat_history_.end());
        }
        if (prompt_tokens.size() > 1024) {
            prompt_tokens.erase(prompt_tokens.begin(), prompt_tokens.end() - 1024);
        }
        generation_.reset();
        comparison_.reset();
        comparison_model_.reset();
        generated_ = 0;
        comparison_generated_ = 0;
        const bool use_adapter = adapter_ && !base;
        generation_step_ = use_adapter ? adapter_->state().step : model_->state().step;
        generation_on_adapter_ = use_adapter;
        generation_settings_ = preferences_;
        if (use_adapter) {
            generation_.emplace(*adapter_, prompt_tokens, generation_settings_.sampling);
        } else {
            generation_.emplace(*model_, prompt_tokens, generation_settings_.sampling);
        }
        if (compare) {
            if (adapter_) {
                comparison_.emplace(*model_, prompt_tokens, generation_settings_.sampling);
                comparison_label_ = tr("Base", "Basis");
            } else {
                const auto path = tagged_path(checkpoint_path(), ".initial");
                auto loaded = st::load_checkpoint(path, replacement_budget());
                verify_cursor(loaded.cursor, loaded.model.config());
                comparison_model_ = std::make_unique<st::Model>(std::move(loaded.model));
                comparison_.emplace(*comparison_model_, prompt_tokens, generation_settings_.sampling);
                comparison_label_ = tr("Initial", "Ausgangsmodell");
            }
        }
        generation_running_ = true;
        show_generation();
    }

    void advance_generation() {
        if (!generation_running_) {
            return;
        }
        try {
            generation_->next();
            ++generated_;
            if (comparison_) {
                comparison_->next();
                ++comparison_generated_;
            }
            if (generated_ >= generation_settings_.max_tokens && generated_ != 0) {
                generation_running_ = false;
            }
        } catch (...) {
            generation_running_ = false;
            throw;
        }
        chat_history_ = generation_->tokens();
        show_generation();
    }

    void export_generation() {
        if (!generation_ || generated_ == 0) {
            throw std::runtime_error("Generate text before exporting");
        }
        ensure_storage();
        const auto& tokens = generation_->tokens();
        const std::vector<std::uint16_t> response(tokens.end() - static_cast<std::ptrdiff_t>(generated_), tokens.end());
        const std::vector<std::uint16_t> prompt(tokens.begin(), tokens.end() - static_cast<std::ptrdiff_t>(generated_));
        auto output = output_fields();
        output << "SwitchTrain NX sample\nProject: " << project_ << "\nDataset ID: " << data_.id()
               << "\nModel: " << (generation_on_adapter_ ? "LoRA" : "base") << "\nStep: " << generation_step_
               << "\nSampling (temperature top-k top-p penalty seed length): " << write_sampling(generation_settings_)
               << "\n\nPrompt:\n" << sample_text(prompt) << "\n\nOutput:\n" << sample_text(response) << "\n";
        const auto path = std::string(kExportDir) + '/' + project_ + '-' + std::to_string(std::time(nullptr)) +
                          '-' + std::to_string(armGetSystemTick()) + ".txt";
        write_text_file(path, output.str());
        modal_text_ += "\n" + std::string(tr("Saved to exports/", "Unter exports/ gespeichert"));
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
        self_test_status_ = passed ? "passed" : "failed";
        modal_text_ += "\n" +
                       std::string(tr("[X] writes the device report, [Y] runs benchmarks.",
                                      "[X] schreibt den Geraetebericht, [Y] startet Benchmarks."));
        dialog_ = Dialog::Diagnostics;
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
                      tr(" KiB estimated", " KiB geschätzt") + '\n' +
                      tr("New model positions: ", "Positionen neuer Modelle: ") +
                      (rotary_ ? "RoPE" : tr("Absolute", "Absolut")) + "\n" +
                      tr("Training targets and optimizer are configured in Settings.",
                         "Trainingsziel und Optimizer werden in den Einstellungen gewählt.");
        if (adapter_) {
            const auto& targets = adapter_->configs();
            modal_text_ += "\nLoRA: " + std::to_string(targets.size()) + tr(" targets / ", " Ziele / ") +
                           std::to_string(st::Adapter::parameter_count(shape, targets)) +
                           tr(" parameters / ", " Parameter / ") +
                           std::to_string(st::Adapter::required_bytes(shape, targets) / 1024) + " KiB";
        }
        dialog_ = Dialog::Models;
    }

    void create_model(int preset) {
        dialog_ = Dialog::None;
        if (adapter_) {
            throw std::runtime_error(
                tr("Exit LoRA mode before creating a model", "Vor dem Erstellen LoRA beenden"));
        }
        st::Config shape = config();
        std::uint32_t seed = 23;
        if (preset == 1) {
            shape.context = 32;
            shape.width = 64;
            shape.hidden = 128;
            shape.layers = 2;
        } else if (preset == 0) {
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
        shape.positions = rotary_ ? st::PositionEncoding::Rotary : st::PositionEncoding::Absolute;
        if (shape.context > kMaxContext || shape.context >= data_.corpus.validation_bytes() ||
            shape.context >= data_.corpus.train_bytes() || shape.width > 128 || shape.layers > 4 ||
            shape.hidden > 512 || shape.heads > 8) {
            throw std::runtime_error(
                tr("Use context <=64, width <=128, heads <=8, FFN <=512, and layers <=4",
                   "Kontext <=64, Breite <=128, Koepfe <=8, FFN <=512, Schichten <=4"));
        }
        if (st::Model::required_bytes(shape) > replacement_budget()) {
            auto small = shape;
            while (small.context > 1 && st::Model::required_bytes(small) > replacement_budget()) {
                --small.context;
            }
            throw std::runtime_error(std::string(tr("Try Quick preset or Application Mode; context estimate: ",
                                                     "Quick-Preset oder Application Mode nutzen; Kontextschätzung: ")) +
                                     (st::Model::required_bytes(small) <= replacement_budget() ? std::to_string(small.context) : "--"));
        }
        auto replacement = std::make_unique<st::Model>(shape, seed, replacement_budget());
        replacement->set_linear_backend(gpu_.get());
        const float initial_loss = validate_on(*replacement, data_, nullptr, shape.context);
        if (session().dirty) {
            save();
        }
        reset_generation();
        model_ = std::move(replacement);
        base_session_ = {};
        base_session_.cursor.dataset_id = data_.id();
        base_session_.cursor.random_state = seed;
        base_session_.cursor.validation_loss = initial_loss;
        if (wizard_goal_) {
            wizard_goal_ = false;
            edit_goal();
            show_settings();
            return;
        }
        message("Model created. Select Start to train.", "Modell erstellt. Mit Start trainieren.");
    }

    void toggle_adapter() {
        running_ = false;
        if (session().dirty) {
            save();
        }
        if (adapter_) {
            reset_generation();
            adapter_.reset();
            adapter_session_ = {};
            message("Base training selected", "Basistraining ausgewaehlt");
            return;
        }
        if (!model_ || model_->state().step == 0) {
            throw std::runtime_error(tr("Train or load a native base checkpoint first",
                                        "Zuerst ein Basismodell trainieren oder laden"));
        }
        modal_title_ = tr("Create LoRA adapter", "LoRA-Adapter erstellen");
        modal_text_ = tr("Default: output head, rank 4, alpha 8.", "Standard: Ausgabekopf, Rang 4, Alpha 8.");
        modal_text_ += "\n" + std::string(tr("Target flags: 1 QKV, 2 attention output, 4 FF up, 8 FF down, 16 head.",
                                             "Zielflags: 1 QKV, 2 Attention-Ausgabe, 4 FF auf, 8 FF ab, 16 Ausgabekopf."));
        modal_text_ += "\n" + std::string(tr("Add flags to select targets. Layers are zero-based.",
                                             "Flags addieren, um Ziele zu kombinieren. Schichtzählung beginnt bei 0."));
        dialog_ = Dialog::Adapters;
    }

    void create_adapter(bool custom) {
        unsigned rank = 4, targets = 16, layer = 0;
        float alpha = 8.0F;
        if (custom) {
            const auto text = input(tr("Rank Alpha Target Flags Layer", "Rang Alpha Zielflags Schicht"), "4 8 16 0", 48);
            if (!text) {
                return;
            }
            auto source = fields(*text);
            if (!(source >> rank >> alpha >> targets >> layer) || !at_end(source) || targets == 0 || targets > 31) {
                throw std::invalid_argument("Expected rank, alpha, target flags 1–31, and layer");
            }
        }
        std::vector<st::AdapterConfig> configs;
        for (unsigned target = 0; target < 5; ++target) {
            if ((targets & (1U << target)) != 0) {
                configs.push_back({rank, alpha, static_cast<st::AdapterTarget>(target), target == 4 ? 0U : layer});
            }
        }
        if (st::Adapter::required_bytes(model_->config(), configs) > budget()) {
            throw std::runtime_error("LoRA exceeds memory budget. Use a smaller rank, fewer targets or Application Mode.");
        }
        reset_generation();
        adapter_ = std::make_unique<st::Adapter>(st::Adapter::multi(*model_, std::move(configs), 29, budget()));
        adapter_session_ = {};
        adapter_session_.cursor.dataset_id = data_.id();
        adapter_session_.options.learning_rate = 0.005f;
        adapter_session_.cursor.validation_loss = validate();
        message("Base frozen. Start LoRA or load its checkpoint.", "Basis fixiert. LoRA starten oder Stand laden.");
        model_details();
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
                preferences_.german = !preferences_.german;
                save_preferences();
                message("Language switched", "Sprache gewechselt");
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

    std::string_view dialog_hints() const {
        switch (dialog_) {
        case Dialog::Message:
            return tr("Press [A] to close.", "[A] druecken, um zu schliessen.");
        case Dialog::Models:
            return tr(
                "[A] Custom model  [X] Quick model  [Y] Position RoPE/absolute  [B] Close",
                "[A] Eigenes Modell  [X] Quick-Modell  [Y] Position RoPE/absolut  [B] Schliessen");
        case Dialog::Settings:
            return tr("[A] Training goal  [X] Expert values  [Y] Sampling  [B] Close",
                      "[A] Trainingsziel  [X] Expertenwerte  [Y] Sampling  [B] Schliessen");
        case Dialog::Generation:
            return generation_running_
                       ? tr("Generating... press [B] to cancel.", "Generiert... [B] bricht ab.")
                       : tr("[A] Generate  [X] Generate with comparison  [Y] Chat mode  [R] Export "
                            " [B] Close",
                            "[A] Generieren  [X] Mit Vergleich generieren  [Y] Chat-Modus  [R] "
                            "Exportieren  [B] Schliessen");
        case Dialog::Projects:
            return tr(
                "[Up]/[Down] choose  [A] Open  [X] New project  [Y] Continue weights  [B] Close",
                "[Hoch]/[Runter] waehlen  [A] Oeffnen  [X] Neues Projekt  [Y] Gewichte fortsetzen  "
                "[B] Schliessen");
        case Dialog::Recovery:
            return tr("[A] Resume  [B] Skip", "[A] Fortsetzen  [B] Ueberspringen");
        case Dialog::Datasets:
            return tr(
                "[Up]/[Down] choose  [A] Open  [X] Advanced  [Y] Details  [B] Close",
                "[Hoch]/[Runter] waehlen  [A] Oeffnen  [X] Erweitert  [Y] Details  [B] Schliessen");
        case Dialog::Diagnostics:
            return tr("[A] Self-test  [X] Device report  [Y] Benchmarks  [B] Close",
                      "[A] Selbsttest  [X] Geraetebericht  [Y] Benchmarks  [B] Schliessen");
        case Dialog::Adapters:
            return tr("[A] Default adapter  [X] Custom adapter  [B] Close",
                      "[A] Standardadapter  [X] Eigenen Adapter  [B] Schliessen");
        case Dialog::None:
            return {};
        }
        return {};
    }

    void dialog_frame(u64 buttons, int touch_action) {
        if (dialog_ == Dialog::Generation && generation_running_) {
            if ((buttons & HidNpadButton_B) != 0) {
                generation_running_ = false;
                reset_generation();
                message("Generation cancelled", "Generierung abgebrochen");
                return;
            }
            advance_generation();
            return;
        }
        if ((buttons & HidNpadButton_B) != 0) {
            dialog_ = Dialog::None;
            return;
        }
        if (dialog_ == Dialog::Datasets && !dataset_files_.empty()) {
            if ((buttons & HidNpadButton_Up) != 0) {
                dataset_index_ =
                    dataset_index_ == 0 ? dataset_files_.size() - 1 : dataset_index_ - 1;
                show_datasets(false);
                return;
            }
            if ((buttons & HidNpadButton_Down) != 0) {
                dataset_index_ =
                    dataset_index_ + 1 == dataset_files_.size() ? 0 : dataset_index_ + 1;
                show_datasets(false);
                return;
            }
        }
        if (dialog_ == Dialog::Projects && !saved_projects_.empty()) {
            if ((buttons & HidNpadButton_Up) != 0) {
                project_selection_ =
                    project_selection_ == 0 ? saved_projects_.size() - 1 : project_selection_ - 1;
                show_projects();
                return;
            }
            if ((buttons & HidNpadButton_Down) != 0) {
                project_selection_ =
                    project_selection_ + 1 == saved_projects_.size() ? 0 : project_selection_ + 1;
                show_projects();
                return;
            }
        }
        if (dialog_ == Dialog::Generation && !prompts_.empty()) {
            if ((buttons & HidNpadButton_Up) != 0) {
                prompt_index_ = prompt_index_ == 0 ? prompts_.size() - 1 : prompt_index_ - 1;
                show_generation();
                return;
            }
            if ((buttons & HidNpadButton_Down) != 0) {
                prompt_index_ = prompt_index_ + 1 == prompts_.size() ? 0 : prompt_index_ + 1;
                show_generation();
                return;
            }
        }
        const bool activate = (buttons & HidNpadButton_A) != 0 || touch_action >= 0;
        switch (dialog_) {
        case Dialog::Message:
            if (activate) {
                dialog_ = Dialog::None;
            }
            break;
        case Dialog::Models:
            if ((buttons & HidNpadButton_X) != 0) {
                create_model(1);
            } else if ((buttons & HidNpadButton_Y) != 0) {
                rotary_ = !rotary_;
                model_details();
            } else if (activate) {
                create_model(0);
            }
            break;
        case Dialog::Settings:
            if ((buttons & HidNpadButton_X) != 0) {
                edit_expert();
                show_settings();
            } else if ((buttons & HidNpadButton_Y) != 0) {
                edit_sampling();
                show_settings();
            } else if (activate) {
                edit_goal();
                show_settings();
            }
            break;
        case Dialog::Generation:
            if ((buttons & HidNpadButton_R) != 0) {
                export_generation();
            } else if ((buttons & HidNpadButton_X) != 0) {
                start_generation(false, true, false);
            } else if ((buttons & HidNpadButton_Y) != 0) {
                start_generation(true, false, false);
            } else if (activate) {
                start_generation(false, false, false);
            }
            break;
        case Dialog::Projects:
            if ((buttons & HidNpadButton_X) != 0) {
                begin_project(false);
            } else if ((buttons & HidNpadButton_Y) != 0) {
                begin_project(true);
            } else if (activate) {
                if (project_selection_ >= saved_projects_.size()) {
                    throw std::runtime_error(
                        tr("Select a saved project with Up and Down first",
                           "Zuerst ein gespeichertes Projekt mit Hoch und Runter waehlen"));
                }
                const auto recent = read_recent(project_path(saved_projects_[project_selection_]));
                if (!recent) {
                    throw std::runtime_error("Saved project is unreadable");
                }
                open_project(*recent);
            }
            break;
        case Dialog::Recovery:
            if (activate && pending_recovery_) {
                auto recent = std::exchange(pending_recovery_, std::nullopt);
                open_project(*recent);
            }
            break;
        case Dialog::Datasets:
            if ((buttons & HidNpadButton_X) != 0) {
                choose_dataset(true);
            } else if ((buttons & HidNpadButton_Y) != 0) {
                dataset_details();
            } else if (activate) {
                choose_dataset(false);
            }
            break;
        case Dialog::Diagnostics:
            if ((buttons & HidNpadButton_X) != 0) {
                write_report();
            } else if ((buttons & HidNpadButton_Y) != 0) {
                run_benchmarks();
            } else if (activate) {
                self_test();
            }
            break;
        case Dialog::Adapters:
            if ((buttons & HidNpadButton_X) != 0) {
                create_adapter(true);
            } else if (activate) {
                create_adapter(false);
            }
            break;
        case Dialog::None:
            break;
        }
    }

    void write_report() {
        running_ = false;
        write_device_diagnostics(applet_, static_cast<bool>(gpu_), memory_total_, memory_used_,
                                 battery_, temperature_, self_test_status_);
        message("Diagnostics written to logs/diagnostics.txt",
                "Diagnose in logs/diagnostics.txt gespeichert");
    }

    void run_benchmarks() {
        running_ = false;
        const auto summary = run_device_benchmarks(gpu_.get());
        modal_title_ = tr("Device benchmarks", "Geraete-Benchmarks");
        modal_text_ = summary + "\n" +
                      tr("Results are stored in benchmarks/ on the SD card.",
                         "Ergebnisse liegen unter benchmarks/ auf der SD-Karte.");
        dialog_ = Dialog::Diagnostics;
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
        if (preferences_.show_validation && history.size() > 1) {
            const auto window = static_cast<std::uint64_t>(history.size() - 1);
            const auto current = training_step();
            const auto origin = current >= window ? current - window : 0;
            auto plot = [this, canvas, low, range, origin, window](std::uint64_t step,
                                                                   float loss) mutable {
                if (step < origin || loss < 0) {
                    return std::make_pair(-1, -1);
                }
                const auto clamped = std::min(loss, range + low);
                const int px = 68 + static_cast<int>(684 * (step - origin) /
                                                     std::max<std::uint64_t>(window, 1));
                const int py = 404 - static_cast<int>(180 * (clamped - low) / range);
                return std::make_pair(std::min(std::max(px, 68), 752),
                                      std::min(std::max(py, 225), 404));
            };
            const auto& validation = session().validation_history;
            for (std::size_t i = 0; i < validation.size(); ++i) {
                const auto point = plot(validation[i].first, validation[i].second);
                if (point.first < 0) {
                    continue;
                }
                canvas.fill({point.first - 2, point.second - 2, 5, 5}, secondary);
                if (i != 0) {
                    const auto previous = plot(validation[i - 1].first, validation[i - 1].second);
                    if (previous.first >= 0) {
                        canvas.line(previous.first, previous.second, point.first, point.second,
                                    secondary);
                    }
                }
            }
        }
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
    bool running_ = false;
    bool status_error_ = false;
    Dialog dialog_ = Dialog::None;
    bool generation_running_ = false;
    bool generation_on_adapter_ = false;
    bool rotary_ = false;
    bool continue_weights_ = false;
    bool project_wizard_ = false;
    bool wizard_goal_ = false;
    int selection_ = 0;
    std::size_t generated_ = 0;
    std::size_t comparison_generated_ = 0;
    std::size_t prompt_index_ = 0;
    std::size_t dataset_index_ = 0;
    std::size_t project_selection_ = 0;
    std::uint64_t generation_step_ = 0;
    Data data_ = demo();
    Preferences preferences_;
    std::string project_ = "default";
    std::deque<std::string> prompts_;
    std::vector<std::string> dataset_files_;
    std::vector<std::string> saved_projects_;
    std::string last_prompt_;
    std::string comparison_label_;
    std::string pending_project_;
    std::string self_test_status_ = "unknown";
    std::vector<std::uint16_t> chat_history_;
    std::optional<st::GenerationSession> generation_;
    std::optional<st::GenerationSession> comparison_;
    std::unique_ptr<st::Model> comparison_model_;
    std::optional<Recent> pending_recovery_;
    Preferences generation_settings_;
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
