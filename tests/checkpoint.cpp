#include "st/checkpoint.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef STNX_TEST_HORIZON_RENAME
#include <cerrno>
#include <cstring>
#include <sys/statvfs.h>

namespace {
bool fail_temporary_rename = false;
bool simulate_full_volume = false;
} // namespace

extern "C" int __real_rename(const char*, const char*);
extern "C" int __real_statvfs(const char*, struct statvfs*);

extern "C" int __wrap_statvfs(const char* path, struct statvfs* info) {
    const int result = __real_statvfs(path, info);
    if (result == 0 && simulate_full_volume) {
        info->f_bavail = 0;
    }
    return result;
}

extern "C" int __wrap_rename(const char* old_path, const char* new_path) {
    if (std::filesystem::exists(new_path)) {
        errno = EEXIST;
        return -1;
    }
    if (fail_temporary_rename && std::strstr(old_path, ".tmp.")) {
        fail_temporary_rename = false;
        errno = EIO;
        return -1;
    }
    return __real_rename(old_path, new_path);
}
#endif

namespace {

namespace fs = std::filesystem;

struct Workspace {
    fs::path directory;

    Workspace() {
        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
        directory =
            fs::temp_directory_path() / ("switchtrain-checkpoint-" + std::to_string(timestamp));
        if (!fs::create_directory(directory)) {
            throw std::runtime_error("Unable to create test directory");
        }
    }

    ~Workspace() {
        std::error_code error;
        fs::remove_all(directory, error);
    }
};

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Test> void expect_rejection(Test test, const char* message) {
    try {
        test();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

std::vector<char> read_bytes(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    check(static_cast<bool>(input), "Unable to open checkpoint fixture");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void write_bytes(const fs::path& path, const std::vector<char>& data) {
    std::ofstream output(path, std::ios::binary);
    output.write(data.data(), static_cast<std::streamsize>(data.size()));
    check(static_cast<bool>(output), "Unable to write checkpoint fixture");
}

bool same_state(const st::State& first, const st::State& second) {
    return first.step == second.step && first.weights == second.weights &&
           first.first == second.first && first.second == second.second;
}

void exercise_checkpoints(const Workspace& workspace) {
    const auto path = workspace.directory / "run.stnx";
    const auto damaged = workspace.directory / "damaged.stnx";
    const st::Config config{16, 5, 12, 3, 24, 2};
    st::Model model(config, 27);
    st::Options options;
    options.optimizer = st::Optimizer::AdamW;
    options.learning_rate = 0.003f;
    options.weight_decay = 0.02f;
    options.clip_norm = 1.25f;
    options.beta1 = 0.85f;
    options.beta2 = 0.97f;
    options.epsilon = 1e-6f;
    const std::vector<uint16_t> tokens{0, 4, 8, 12, 15, 2};
    model.train(tokens, options);
    const st::CheckpointCursor cursor{3, 900, 0x1122334455667788ULL, 159, 2.5f};
    st::save_checkpoint(path.u8string(), model, options, cursor);
    check(read_bytes(path).at(8) == 1, "Default absolute model stopped writing v1");
    auto loaded = st::load_checkpoint(path.u8string(), st::Model::required_bytes(config));
    const auto& restored = loaded.model.config();
    check(restored.vocab == config.vocab && restored.context == config.context &&
              restored.width == config.width && restored.heads == config.heads &&
              restored.hidden == config.hidden && restored.layers == config.layers,
          "Checkpoint changed model configuration");
    check(loaded.options.optimizer == options.optimizer &&
              loaded.options.learning_rate == options.learning_rate &&
              loaded.options.weight_decay == options.weight_decay &&
              loaded.options.clip_norm == options.clip_norm &&
              loaded.options.beta1 == options.beta1 && loaded.options.beta2 == options.beta2 &&
              loaded.options.epsilon == options.epsilon,
          "Checkpoint changed optimizer options");
    check(loaded.cursor.epoch == cursor.epoch && loaded.cursor.position == cursor.position &&
              loaded.cursor.dataset_id == cursor.dataset_id &&
              loaded.cursor.random_state == cursor.random_state &&
              loaded.cursor.validation_loss == cursor.validation_loss,
          "Checkpoint changed the dataset cursor");
    check(same_state(model.state(), loaded.model.state()),
          "Checkpoint round trip changed model state");
    check(model.train(tokens, options) == loaded.model.train(tokens, loaded.options),
          "Next training loss differs after reloading");
    check(same_state(model.state(), loaded.model.state()), "Resumed optimizer updates diverged");

    const auto initial_bytes = read_bytes(path);
#ifdef STNX_TEST_HORIZON_RENAME
    simulate_full_volume = true;
    expect_rejection([&] { st::save_checkpoint(path.u8string(), model, options); },
                     "A full volume accepted a new checkpoint");
    simulate_full_volume = false;
    check(read_bytes(path) == initial_bytes, "Low disk space changed the previous checkpoint");
    fail_temporary_rename = true;
    expect_rejection([&] { st::save_checkpoint(path.u8string(), model, options); },
                     "Writer ignored a publication failure");
    check(read_bytes(path) == initial_bytes, "Publication failure lost the prior checkpoint");
#endif
    st::Options invalid = options;
    invalid.learning_rate = std::numeric_limits<float>::quiet_NaN();
    expect_rejection([&] { st::save_checkpoint(path.u8string(), model, invalid); },
                     "Writer accepted invalid optimizer settings");
    check(read_bytes(path) == initial_bytes, "Failed save overwrote an existing checkpoint");
    st::save_checkpoint(path.u8string(), model, options);
    const auto replacement = st::load_checkpoint(path.u8string());
    check(!replacement.recovered, "Expected to open the primary checkpoint");
    check(!replacement.cursor.validation_loss.has_value(), "Expected an absent validation metric");
    check(same_state(model.state(), replacement.model.state()),
          "Replacing an existing checkpoint failed");

    auto bytes = read_bytes(path);
    bytes.at(bytes.size() - 6) ^= 0x01;
    write_bytes(damaged, bytes);
    expect_rejection([&] { st::load_checkpoint(damaged.u8string()); },
                     "Reader accepted a modified payload");
    bytes = read_bytes(path);
    bytes.pop_back();
    write_bytes(damaged, bytes);
    expect_rejection([&] { st::load_checkpoint(damaged.u8string()); },
                     "Reader accepted a truncated checkpoint");
    bytes = read_bytes(path);
    bytes.push_back(0);
    write_bytes(damaged, bytes);
    expect_rejection([&] { st::load_checkpoint(damaged.u8string()); },
                     "Reader accepted trailing data");
    bytes = read_bytes(path);
    bytes.at(8) ^= 0x02;
    write_bytes(damaged, bytes);
    expect_rejection([&] { st::load_checkpoint(damaged.u8string()); },
                     "Reader accepted an unknown format version");
    expect_rejection([&] { st::load_checkpoint(path.u8string(), 1); },
                     "Reader accepted an insufficient memory budget");
    expect_rejection(
        [&] { st::load_checkpoint((workspace.directory / "missing.stnx").u8string()); },
        "Reader accepted a missing file");
#ifdef STNX_TEST_HORIZON_RENAME
    write_bytes(path, {'x'});
    const auto recovered = st::load_checkpoint(path.u8string());
    check(recovered.recovered && recovered.model.state().step + 1 == model.state().step,
          "Reader did not recover the prior checkpoint");
#endif
}

void exercise_adapters(const Workspace& workspace) {
    const auto path = workspace.directory / "run.stna";
    const auto damaged = workspace.directory / "damaged.stna";
    const st::Config config{16, 5, 12, 3, 24, 2};
    st::Model base(config, 27);
    const auto initial_base = base.state();
    const st::AdapterConfig adapter_config{4, 8.0f, st::AdapterTarget::AttentionOutput, 1};
    st::Adapter adapter(base, adapter_config, 97);
    const std::vector<uint16_t> tokens{0, 4, 8, 12, 15, 2};
    st::Options options;
    options.learning_rate = 0.02f;
    adapter.train(tokens, options);
    const st::CheckpointCursor cursor{2, 64, 18, 19, 3.0f};
    st::save_adapter(path.u8string(), adapter, options, cursor);
    auto loaded = st::load_adapter(path.u8string(), base,
                                   st::Adapter::required_bytes(config, adapter_config));
    const auto& restored = loaded.adapter.adapter_config();
    check(restored.rank == adapter_config.rank && restored.alpha == adapter_config.alpha &&
              restored.target == adapter_config.target && restored.layer == adapter_config.layer,
          "Adapter file changed adapter configuration");
    check(&loaded.adapter.base_model() == &base, "Adapter file lost the base reference");
    check(loaded.options.learning_rate == options.learning_rate &&
              loaded.cursor.validation_loss == cursor.validation_loss,
          "Adapter file lost resume metadata");
    check(same_state(adapter.state(), loaded.adapter.state()),
          "Adapter file changed adapter state");
    check(adapter.train(tokens, options) == loaded.adapter.train(tokens, loaded.options),
          "Reloaded adapter training loss diverged");
    check(same_state(adapter.state(), loaded.adapter.state()), "Reloaded adapter updates diverged");
    check(same_state(base.state(), initial_base), "Adapter file operations modified the base");

    st::Model wrong_base(config, 28);
    expect_rejection([&] { st::load_adapter(path.u8string(), wrong_base); },
                     "Adapter file accepted different base weights");
    expect_rejection([&] { st::load_adapter(path.u8string(), base, 1); },
                     "Adapter file accepted an inadequate budget");
    expect_rejection([&] { st::load_checkpoint(path.u8string()); },
                     "Checkpoint loader accepted an adapter file");
    auto bytes = read_bytes(path);
    bytes.at(bytes.size() - 6) ^= 0x01;
    write_bytes(damaged, bytes);
    expect_rejection([&] { st::load_adapter(damaged.u8string(), base); },
                     "Adapter loader accepted modified payload");
}

void exercise_v2(const Workspace& workspace) {
    const auto model_path = workspace.directory / "rotary.stnx";
    const auto adapter_path = workspace.directory / "multiple.stna";
    const st::Config config{16, 5, 12, 3, 24, 2, st::PositionEncoding::Rotary};
    st::Model model(config, 27);
    const std::vector<std::uint16_t> tokens{0, 4, 8, 12, 15, 2};
    const st::Options options;
    model.train(tokens, options);
    st::save_checkpoint(model_path.u8string(), model, options);
    const auto loaded = st::load_checkpoint(model_path.u8string());
    check(loaded.model.config().positions == st::PositionEncoding::Rotary &&
              same_state(model.state(), loaded.model.state()),
          "v2 model lost its rotary layout or training state");
    const std::vector<st::AdapterConfig> targets{{2, 4.f, st::AdapterTarget::Qkv, 1},
                                                 {4, 8.f, st::AdapterTarget::Output, 0}};
    auto adapter = st::Adapter::multi(model, targets, 12);
    adapter.train(tokens, options);
    st::save_adapter(adapter_path.u8string(), adapter, options);
    auto revived = st::load_adapter(adapter_path.u8string(), loaded.model);
    check(revived.adapter.configs().size() == 2 && revived.adapter.configs()[0].layer == 1 &&
              revived.adapter.configs()[1].target == st::AdapterTarget::Output &&
              same_state(revived.adapter.state(), adapter.state()),
          "v2 adapter lost its projections or optimizer state");
    check(revived.adapter.train(tokens, options) == adapter.train(tokens, options),
          "Resumed v2 adapter changed the next result");
    auto absolute = config;
    absolute.positions = st::PositionEncoding::Absolute;
    st::Model wrong_base(absolute, model.state());
    expect_rejection(
        [&] { st::load_adapter(adapter_path.u8string(), wrong_base); },
        "A rotary adapter was accepted against an absolute base with the same weights");
}

} // namespace

int main() {
    try {
        const Workspace workspace;
        exercise_checkpoints(workspace);
        exercise_adapters(workspace);
        exercise_v2(workspace);
        std::cout << "Checkpoint and adapter round trip, resume, and rejection tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
