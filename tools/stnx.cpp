#include "st/checkpoint.hpp"
#include "st/dataset.hpp"

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::uint32_t integer(std::string_view input) {
    std::uint32_t value = 0;
    const auto end = input.data() + input.size();
    const auto result = std::from_chars(input.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::invalid_argument("Expected a non-negative integer");
    }
    return value;
}

void print_checkpoint(const st::Model& model, const st::State& state, const st::Options& options,
                      const st::CheckpointCursor& cursor, const char* type, bool recovered) {
    const auto& config = model.config();
    std::cout << "{\"type\":\"" << type << "\",\"step\":" << state.step
              << ",\"epoch\":" << cursor.epoch << ",\"dataset_id\":" << cursor.dataset_id
              << ",\"dataset_position\":" << cursor.position
              << ",\"parameter_count\":" << state.weights.size() << ",\"vocab\":" << config.vocab
              << ",\"context\":" << config.context << ",\"width\":" << config.width
              << ",\"heads\":" << config.heads << ",\"hidden\":" << config.hidden
              << ",\"layers\":" << config.layers
              << ",\"position_encoding\":" << static_cast<unsigned>(config.positions)
              << ",\"optimizer\":" << static_cast<unsigned>(options.optimizer)
              << ",\"learning_rate\":" << options.learning_rate
              << ",\"weight_decay\":" << options.weight_decay
              << ",\"clip_norm\":" << options.clip_norm << ",\"beta1\":" << options.beta1
              << ",\"beta2\":" << options.beta2 << ",\"epsilon\":" << options.epsilon
              << ",\"recovered\":" << (recovered ? "true" : "false") << ",\"validation_loss\":";
    if (cursor.validation_loss) {
        std::cout << *cursor.validation_loss;
    } else {
        std::cout << "null";
    }
    std::cout << "}\n";
}

void run_training(std::string_view text, const std::string& checkpoint, st::Model& model,
                  const st::Options& options, st::CheckpointCursor cursor, std::uint32_t steps) {
    if (steps == 0 || model.config().vocab != 256) {
        throw std::invalid_argument("Training requires at least one step and a byte model");
    }
    const auto context = model.config().context;
    st::DatasetOptions data_options;
    data_options.context = context;
    const auto dataset = st::Dataset::open(std::string(text), {}, data_options);
    if (model.state().step != 0 && cursor.dataset_id != dataset.id()) {
        throw std::invalid_argument("Checkpoint dataset fingerprint differs from the input");
    }
    if (cursor.position >= dataset.train_bytes() - context) {
        throw std::invalid_argument("Checkpoint cursor is outside the training split");
    }
    cursor.dataset_id = dataset.id();
    const auto held_out = dataset.validation_windows(context);
    std::cout << "step,epoch,training_loss\n";
    for (std::uint32_t i = 0; i < steps; ++i) {
        const auto batch = dataset.training_window(cursor.position, context, cursor.epoch);
        const auto loss = model.train(batch.tokens, options);
        cursor.position = dataset.next_position(cursor.position, context);
        if (cursor.position == 0) {
            ++cursor.epoch;
        }
        std::cout << model.state().step << ',' << cursor.epoch << ',' << loss << '\n';
    }
    double sum = 0;
    std::size_t count = 0;
    for (const auto& window : held_out) {
        const auto targets = window.tokens.size() - 1;
        sum += model.loss(window.tokens) * static_cast<double>(targets);
        count += targets;
    }
    if (count) {
        cursor.validation_loss = static_cast<float>(sum / count);
    }
    st::save_checkpoint(checkpoint, model, options, cursor);
}

int command(int argc, char** argv) {
    const std::string_view action = argc > 1 ? argv[1] : "";
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (action == "train" && (argc == 5 || argc == 6)) {
        if (std::filesystem::exists(std::filesystem::u8path(argv[3]))) {
            throw std::invalid_argument("Output already exists. Use resume to continue it.");
        }
        st::Model model({}, argc == 6 ? integer(argv[5]) : 23);
        run_training(argv[2], argv[3], model, {}, {}, integer(argv[4]));
        return EXIT_SUCCESS;
    }
    if (action == "resume" && argc == 5) {
        auto loaded = st::load_checkpoint(argv[3]);
        run_training(argv[2], argv[3], loaded.model, loaded.options, loaded.cursor,
                     integer(argv[4]));
        return EXIT_SUCCESS;
    }
    if (action == "merge" && argc == 5) {
        if (std::filesystem::exists(std::filesystem::u8path(argv[4]))) {
            throw std::invalid_argument("Merged checkpoint output already exists");
        }
        const auto loaded = st::load_checkpoint(argv[2]);
        const auto adapter = st::load_adapter(argv[3], loaded.model);
        st::save_checkpoint(argv[4], adapter.adapter.merged(), {});
        return EXIT_SUCCESS;
    }
    if (action == "inspect" && (argc == 3 || argc == 4)) {
        const auto loaded = st::load_checkpoint(argc == 4 ? argv[3] : argv[2]);
        if (argc == 4) {
            const auto adapter = st::load_adapter(argv[2], loaded.model);
            print_checkpoint(loaded.model, adapter.adapter.state(), adapter.options, adapter.cursor,
                             "adapter", adapter.recovered);
        } else {
            print_checkpoint(loaded.model, loaded.model.state(), loaded.options, loaded.cursor,
                             "model", loaded.recovered);
        }
        return EXIT_SUCCESS;
    }
    if (action == "sample" && (argc == 5 || argc == 6)) {
        const auto loaded = st::load_checkpoint(argv[2]);
        const std::string_view prompt = argv[3];
        std::vector<std::uint16_t> bytes;
        for (const unsigned char byte : prompt) {
            bytes.push_back(byte);
        }
        const auto count = integer(argv[4]);
        const auto tokens =
            argc == 6 ? st::load_adapter(argv[5], loaded.model).adapter.generate(bytes, count)
                      : loaded.model.generate(bytes, count);
        for (const auto token : tokens) {
            std::cout.put(token <= 255 ? static_cast<char>(token) : '?');
        }
        std::cout << '\n';
        return EXIT_SUCCESS;
    }
    std::cerr << "stnx train TEXT OUT STEPS [SEED]\n"
              << "stnx resume TEXT CHECKPOINT ADDITIONAL_STEPS\n"
              << "stnx inspect CHECKPOINT | stnx inspect ADAPTER BASE\n"
              << "stnx merge BASE ADAPTER OUT\n"
              << "stnx sample CHECKPOINT PROMPT COUNT [ADAPTER]\n";
    return EXIT_FAILURE;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return command(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
