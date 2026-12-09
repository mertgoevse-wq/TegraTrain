#if defined(__SWITCH__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "st/checkpoint.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <fcntl.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <filesystem>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <sys/statvfs.h>
#include <unistd.h>
#endif
#ifdef __SWITCH__
#include <mutex>
#endif

namespace st {
namespace {

using Signature = std::array<unsigned char, 8>;
constexpr Signature checkpoint_magic{'S', 'T', 'N', 'X', 'C', 'K', 'P', 'T'};
constexpr Signature adapter_magic{'S', 'T', 'N', 'X', 'L', 'O', 'R', 'A'};
constexpr uint32_t original_version = 1;
constexpr uint32_t extended_version = 2;
constexpr size_t block_floats = 1024;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct FileCloser {
    void operator()(std::FILE* file) const { std::fclose(file); }
};

using File = std::unique_ptr<std::FILE, FileCloser>;

void check_storage(const std::string& path, const State& state) {
    const auto separator = path.find_last_of("/\\");
    const auto parent =
        separator == std::string::npos ? std::string(".") : path.substr(0, separator + 1);
    const auto payload =
        (static_cast<uint64_t>(state.weights.size()) + state.first.size() + state.second.size()) *
        sizeof(float);
    // Reserve room for the format header and filesystem metadata alongside the old file.
    const auto needed = payload + 4096;
#ifdef _WIN32
    ULARGE_INTEGER available{};
    const bool full = GetDiskFreeSpaceExW(std::filesystem::u8path(parent).c_str(), &available,
                                          nullptr, nullptr) &&
                      available.QuadPart < needed;
#else
    struct statvfs space{};
    const bool known = statvfs(parent.c_str(), &space) == 0 && space.f_frsize != 0;
    const bool full = known && space.f_bavail < (needed + space.f_frsize - 1) / space.f_frsize;
#endif
    if (full) {
        throw std::system_error(std::make_error_code(std::errc::no_space_on_device),
                                "Checkpoint needs room for a new copy");
    }
}

[[noreturn]] void io_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

#ifdef _WIN32
std::filesystem::path native_path(const std::string& path) { return std::filesystem::u8path(path); }
#endif

File open_read(const std::string& path) {
#ifdef _MSC_VER
    std::FILE* file = nullptr;
    errno = _wfopen_s(&file, native_path(path).c_str(), L"rb");
    return File(file);
#elif defined(_WIN32)
    return File(_wfopen(native_path(path).c_str(), L"rb"));
#else
    return File(std::fopen(path.c_str(), "rb"));
#endif
}

void remove_file(const std::string& path) {
#ifdef _WIN32
    _wremove(native_path(path).c_str());
#else
    std::remove(path.c_str());
#endif
}

class TemporaryFile {
  public:
    explicit TemporaryFile(const std::string& destination) {
        static std::atomic<uint64_t> next_id{0};
        for (size_t attempts = 0; attempts < 128; ++attempts) {
            path = destination + ".tmp." + std::to_string(next_id.fetch_add(1));
#ifdef _MSC_VER
            int descriptor = -1;
            errno = _wsopen_s(&descriptor, native_path(path).c_str(),
                              _O_WRONLY | _O_BINARY | _O_CREAT | _O_EXCL, _SH_DENYRW,
                              _S_IREAD | _S_IWRITE);
#elif defined(_WIN32)
            const int descriptor =
                _wopen(native_path(path).c_str(), _O_WRONLY | _O_BINARY | _O_CREAT | _O_EXCL,
                       _S_IREAD | _S_IWRITE);
#else
            const int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
#endif
            if (descriptor >= 0) {
#ifdef _WIN32
                file.reset(_fdopen(descriptor, "wb"));
#else
                file.reset(fdopen(descriptor, "wb"));
#endif
                if (!file) {
                    const int failure = errno;
#ifdef _WIN32
                    _close(descriptor);
#else
                    close(descriptor);
#endif
                    remove_file(path);
                    errno = failure;
                    io_error("Open checkpoint stream");
                }
                return;
            }
            if (errno != EEXIST) {
                io_error("Create checkpoint temporary file");
            }
        }
        throw std::runtime_error("Unable to create a unique checkpoint temporary file");
    }

    ~TemporaryFile() {
        if (!path.empty()) {
            file.reset();
            try {
                remove_file(path);
            } catch (...) {
                // Cleanup must not hide the original error.
            }
        }
    }

    void publish(const std::string& destination) {
        if (std::fflush(file.get()) != 0) {
            io_error("Flush checkpoint");
        }
#ifdef _WIN32
        const int sync_status = _commit(_fileno(file.get()));
#else
        const int sync_status = fsync(fileno(file.get()));
#endif
        if (sync_status != 0) {
            io_error("Sync checkpoint");
        }
        if (std::fclose(file.release()) != 0) {
            io_error("Close checkpoint");
        }
#ifdef _WIN32
        if (!MoveFileExW(native_path(path).c_str(), native_path(destination).c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "Replace checkpoint");
        }
#else
        if (std::rename(path.c_str(), destination.c_str()) != 0) {
#ifdef __SWITCH__
            if (errno != EEXIST) {
                io_error("Publish checkpoint");
            }
            const auto backup = destination + ".prev";
            if (std::remove(backup.c_str()) != 0 && errno != ENOENT) {
                io_error("Remove old checkpoint backup");
            }
            if (std::rename(destination.c_str(), backup.c_str()) != 0) {
                io_error("Rotate checkpoint backup");
            }
            if (std::rename(path.c_str(), destination.c_str()) != 0) {
                const int failure = errno;
                std::rename(backup.c_str(), destination.c_str());
                errno = failure;
                io_error("Publish checkpoint");
            }
#else
            io_error("Replace checkpoint");
#endif
        }
#endif
        path.clear();
    }

    std::string path;
    File file;
};

constexpr std::array<uint32_t, 256> crc_table() {
    std::array<uint32_t, 256> table{};
    for (uint32_t byte = 0; byte < table.size(); ++byte) {
        auto value = byte;
        for (int bit = 0; bit < 8; ++bit) {
            value = (value >> 1) ^ ((value & 1) ? 0xedb88320u : 0u);
        }
        table[byte] = value;
    }
    return table;
}

class Checksum {
  public:
    void add(const unsigned char* bytes, size_t count) {
        static constexpr auto table = crc_table();
        for (size_t index = 0; index < count; ++index) {
            crc = (crc >> 8) ^ table[(crc ^ bytes[index]) & 0xff];
        }
    }

    uint32_t value() const { return crc ^ 0xffffffffu; }

  private:
    uint32_t crc = 0xffffffffu;
};

template <typename UInt> void encode(unsigned char* bytes, UInt value) {
    for (size_t index = 0; index < sizeof(UInt); ++index) {
        bytes[index] = static_cast<unsigned char>(value >> (8 * index));
    }
}

template <typename UInt> UInt decode(const unsigned char* bytes) {
    UInt value = 0;
    for (size_t index = 0; index < sizeof(UInt); ++index) {
        value |= static_cast<UInt>(bytes[index]) << (8 * index);
    }
    return value;
}

uint32_t float_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(value));
    return bits;
}

float from_float_bits(uint32_t bits) {
    float value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct Writer {
    std::FILE* file;
    Checksum checksum{};

    void bytes(const unsigned char* value, size_t count) {
        if (std::fwrite(value, 1, count, file) != count) {
            io_error("Write checkpoint");
        }
        checksum.add(value, count);
    }

    template <typename UInt> void integer(UInt value) {
        std::array<unsigned char, sizeof(UInt)> buffer{};
        encode(buffer.data(), value);
        bytes(buffer.data(), buffer.size());
    }

    void floating(float value) { integer(float_bits(value)); }

    void tensor(const std::vector<float>& values) {
        std::array<unsigned char, block_floats * sizeof(float)> buffer{};
        for (size_t base = 0; base < values.size(); base += block_floats) {
            const size_t count = std::min(block_floats, values.size() - base);
            for (size_t index = 0; index < count; ++index) {
                encode(&buffer[index * sizeof(float)], float_bits(values[base + index]));
            }
            bytes(buffer.data(), count * sizeof(float));
        }
    }
};

struct Reader {
    std::FILE* file;
    Checksum checksum{};

    void bytes(unsigned char* value, size_t count) {
        if (std::fread(value, 1, count, file) != count) {
            if (std::ferror(file)) {
                io_error("Read checkpoint");
            }
            throw std::runtime_error("Truncated checkpoint");
        }
        checksum.add(value, count);
    }

    template <typename UInt = uint32_t> UInt integer() {
        std::array<unsigned char, sizeof(UInt)> buffer{};
        bytes(buffer.data(), buffer.size());
        return decode<UInt>(buffer.data());
    }

    float floating() { return from_float_bits(integer()); }

    std::vector<float> tensor(size_t size) {
        std::vector<float> values(size);
        std::array<unsigned char, block_floats * sizeof(float)> buffer{};
        for (size_t base = 0; base < size; base += block_floats) {
            const size_t count = std::min(block_floats, size - base);
            bytes(buffer.data(), count * sizeof(float));
            for (size_t index = 0; index < count; ++index) {
                values[base + index] =
                    from_float_bits(decode<uint32_t>(&buffer[index * sizeof(float)]));
            }
        }
        return values;
    }
};

constexpr std::array<Optimizer, 4> disk_optimizers{Optimizer::Sgd, Optimizer::Momentum,
                                                   Optimizer::Adam, Optimizer::AdamW};

uint32_t optimizer_id(Optimizer optimizer) {
    for (uint32_t index = 0; index < disk_optimizers.size(); ++index) {
        if (disk_optimizers[index] == optimizer) {
            return index;
        }
    }
    throw std::invalid_argument("Unsupported checkpoint optimizer");
}

void validate_cursor(const CheckpointCursor& cursor) {
    if (cursor.validation_loss &&
        (!std::isfinite(*cursor.validation_loss) || *cursor.validation_loss < 0.f)) {
        throw std::runtime_error("Invalid checkpoint validation loss");
    }
}

File require_file(const std::string& path) {
    auto file = open_read(path);
    if (!file) {
        io_error("Open training state");
    }
    return file;
}

uint32_t read_header(Reader& reader, const Signature& magic) {
    Signature signature{};
    reader.bytes(signature.data(), signature.size());
    const auto version = reader.integer();
    if (signature != magic || (version != original_version && version != extended_version)) {
        throw std::runtime_error("Unsupported training state format");
    }
    return version;
}

Options read_options(Reader& reader) {
    Options options;
    const auto optimizer = reader.integer();
    if (optimizer >= disk_optimizers.size()) {
        throw std::runtime_error("Unknown checkpoint optimizer");
    }
    options.optimizer = disk_optimizers[optimizer];
    options.learning_rate = reader.floating();
    options.weight_decay = reader.floating();
    options.clip_norm = reader.floating();
    options.beta1 = reader.floating();
    options.beta2 = reader.floating();
    options.epsilon = reader.floating();
    validate_options(options);
    return options;
}

CheckpointCursor read_cursor(Reader& reader) {
    CheckpointCursor cursor;
    cursor.epoch = reader.integer<uint64_t>();
    cursor.position = reader.integer<uint64_t>();
    cursor.dataset_id = reader.integer<uint64_t>();
    cursor.random_state = reader.integer();
    const auto has_validation = reader.integer();
    const auto validation_loss = reader.floating();
    if (has_validation == 1) {
        cursor.validation_loss = validation_loss;
    } else if (has_validation != 0 || validation_loss != 0.f) {
        throw std::runtime_error("Invalid checkpoint validation status");
    }
    validate_cursor(cursor);
    return cursor;
}

void read_tensors(Reader& reader, State& state, size_t count, size_t required, size_t budget) {
    if (reader.integer<uint64_t>() != count) {
        throw std::runtime_error("Checkpoint parameter count differs from configuration");
    }
    if (required > budget) {
        throw std::length_error("Training state exceeds the configured memory budget");
    }
    state.weights = reader.tensor(count);
    state.first = reader.tensor(count);
    state.second = reader.tensor(count);
    const auto expected_checksum = reader.checksum.value();
    if (reader.integer() != expected_checksum || std::fgetc(reader.file) != EOF ||
        std::ferror(reader.file)) {
        throw std::runtime_error("Checkpoint integrity check failed");
    }
}

void write_header(Writer& writer, const Signature& magic, uint32_t version) {
    writer.bytes(magic.data(), magic.size());
    writer.integer(version);
}

void write_training_state(Writer& writer, const Options& options, const CheckpointCursor& cursor,
                          const State& state) {
    writer.integer(optimizer_id(options.optimizer));
    writer.floating(options.learning_rate);
    writer.floating(options.weight_decay);
    writer.floating(options.clip_norm);
    writer.floating(options.beta1);
    writer.floating(options.beta2);
    writer.floating(options.epsilon);
    writer.integer(state.step);
    writer.integer(cursor.epoch);
    writer.integer(cursor.position);
    writer.integer(cursor.dataset_id);
    writer.integer(cursor.random_state);
    writer.integer(static_cast<uint32_t>(cursor.validation_loss.has_value()));
    writer.floating(cursor.validation_loss.value_or(0.f));
    writer.integer(static_cast<uint64_t>(state.weights.size()));
    writer.tensor(state.weights);
    writer.tensor(state.first);
    writer.tensor(state.second);
    writer.integer(writer.checksum.value());
}

std::array<uint32_t, 6> config_fields(const Config& config) {
    return {config.vocab, config.context, config.width, config.heads, config.hidden, config.layers};
}

LoadedCheckpoint read_checkpoint(const std::string& path, size_t budget) {
    auto file = require_file(path);
    Reader reader{file.get()};
    const auto version = read_header(reader, checkpoint_magic);
    Config config{reader.integer(), reader.integer(), reader.integer(),
                  reader.integer(), reader.integer(), reader.integer()};
    if (version == extended_version) {
        const auto positions = reader.integer();
        if (positions > static_cast<uint32_t>(PositionEncoding::Rotary)) {
            throw std::runtime_error("Unknown position encoding");
        }
        config.positions = static_cast<PositionEncoding>(positions);
    }
    const auto options = read_options(reader);
    State state;
    state.step = reader.integer<uint64_t>();
    const auto cursor = read_cursor(reader);
    read_tensors(reader, state, Model::parameter_count(config), Model::required_bytes(config),
                 budget);
    return {Model(config, std::move(state), budget), options, cursor};
}

constexpr std::array<AdapterTarget, 5> disk_targets{
    AdapterTarget::Qkv, AdapterTarget::AttentionOutput, AdapterTarget::FeedForwardUp,
    AdapterTarget::FeedForwardDown, AdapterTarget::Output};

uint32_t adapter_target_id(const AdapterConfig& config) {
    const auto target = std::find(disk_targets.begin(), disk_targets.end(), config.target);
    if (target == disk_targets.end()) {
        throw std::invalid_argument("Unknown adapter target");
    }
    return static_cast<uint32_t>(target - disk_targets.begin());
}

uint64_t base_fingerprint(const Model& base) {
    uint64_t hash = 14695981039346656037ull;
    const auto add = [&hash](uint32_t value) {
        for (unsigned shift = 0; shift < 32; shift += 8) {
            hash = (hash ^ ((value >> shift) & 0xffu)) * 1099511628211ull;
        }
    };
    for (const auto value : config_fields(base.config())) {
        add(value);
    }
    if (base.config().positions != PositionEncoding::Absolute) {
        add(static_cast<uint32_t>(base.config().positions));
    }
    for (const float value : base.state().weights) {
        add(float_bits(value));
    }
    return hash;
}

LoadedAdapter read_adapter(const std::string& path, const Model& base, size_t budget) {
    auto file = require_file(path);
    Reader reader{file.get()};
    const auto version = read_header(reader, adapter_magic);
    const auto fingerprint = reader.integer<uint64_t>();
    if (fingerprint != base_fingerprint(base)) {
        throw std::runtime_error("Adapter file belongs to different base weights or architecture");
    }
    const auto target_count = version == extended_version ? reader.integer() : 1;
    if (target_count == 0 || target_count > 4 * base.config().layers + 1) {
        throw std::runtime_error("Invalid adapter target count");
    }
    std::vector<AdapterConfig> configs;
    configs.reserve(target_count);
    for (uint32_t index = 0; index < target_count; ++index) {
        const auto rank = reader.integer();
        const auto alpha = reader.floating();
        const auto target = reader.integer();
        const auto layer = reader.integer();
        if (target >= disk_targets.size()) {
            throw std::runtime_error("Unknown adapter target");
        }
        configs.push_back({rank, alpha, disk_targets[target], layer});
    }
    const auto options = read_options(reader);
    State state;
    state.step = reader.integer<uint64_t>();
    const auto cursor = read_cursor(reader);
    read_tensors(reader, state, Adapter::parameter_count(base.config(), configs),
                 Adapter::required_bytes(base.config(), configs), budget);
    return {Adapter::multi(base, std::move(configs), std::move(state), budget), options, cursor};
}

#ifdef __SWITCH__
std::mutex checkpoint_mutex;
#endif

template <typename Read> auto read_with_recovery(const std::string& path, Read read) {
#ifdef __SWITCH__
    const std::lock_guard<std::mutex> lock(checkpoint_mutex);
    std::exception_ptr failure;
    try {
        return read(path);
    } catch (const std::runtime_error&) {
        failure = std::current_exception();
    } catch (const std::invalid_argument&) {
        failure = std::current_exception();
    }
    // Horizon can reject replacement by rename. The old checkpoint is kept as a
    // sibling.
    const auto backup = path + ".prev";
    auto probe = open_read(backup);
    if (!probe) {
        std::rethrow_exception(failure);
    }
    probe.reset();
    auto recovered = read(backup);
    recovered.recovered = true;
    return recovered;
#else
    return read(path);
#endif
}

} // namespace

void save_checkpoint(const std::string& path, const Model& model, const Options& options,
                     const CheckpointCursor& cursor) {
#ifdef __SWITCH__
    const std::lock_guard<std::mutex> lock(checkpoint_mutex);
#endif
    validate_options(options);
    validate_cursor(cursor);
    check_storage(path, model.state());
    TemporaryFile temporary(path);
    Writer writer{temporary.file.get()};
    const bool extended = model.config().positions != PositionEncoding::Absolute;
    write_header(writer, checkpoint_magic, extended ? extended_version : original_version);
    for (const auto value : config_fields(model.config())) {
        writer.integer(value);
    }
    if (extended) {
        writer.integer(static_cast<uint32_t>(model.config().positions));
    }
    write_training_state(writer, options, cursor, model.state());
    temporary.publish(path);
}

LoadedCheckpoint load_checkpoint(const std::string& path, size_t budget) {
    return read_with_recovery(
        path, [budget](const std::string& file) { return read_checkpoint(file, budget); });
}

void save_adapter(const std::string& path, const Adapter& adapter, const Options& options,
                  const CheckpointCursor& cursor) {
#ifdef __SWITCH__
    const std::lock_guard<std::mutex> lock(checkpoint_mutex);
#endif
    validate_options(options);
    validate_cursor(cursor);
    check_storage(path, adapter.state());
    TemporaryFile temporary(path);
    Writer writer{temporary.file.get()};
    const auto& configs = adapter.configs();
    const bool extended = configs.size() != 1 ||
                          adapter.base_model().config().positions != PositionEncoding::Absolute;
    write_header(writer, adapter_magic, extended ? extended_version : original_version);
    writer.integer(base_fingerprint(adapter.base_model()));
    if (extended) {
        writer.integer(static_cast<uint32_t>(configs.size()));
    }
    for (const auto& config : configs) {
        writer.integer(config.rank);
        writer.floating(config.alpha);
        writer.integer(adapter_target_id(config));
        writer.integer(config.layer);
    }
    write_training_state(writer, options, cursor, adapter.state());
    temporary.publish(path);
}

LoadedAdapter load_adapter(const std::string& path, const Model& base, size_t budget) {
    return read_with_recovery(path, [&base, budget](const std::string& file) {
        return read_adapter(file, base, budget);
    });
}

} // namespace st
