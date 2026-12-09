#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "release_checks.hpp"
#include "st/train.hpp"

#include <switch.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace studio {
namespace {

constexpr char home[] = "sdmc:/switch/SwitchTrainNX";
constexpr char logs[] = "sdmc:/switch/SwitchTrainNX/logs";
constexpr char benchmarks[] = "sdmc:/switch/SwitchTrainNX/benchmarks";
using Clock = std::chrono::steady_clock;

void make_directory(const char* path) {
    if (mkdir(path, 0777) != 0 && errno != EEXIST) {
        throw std::runtime_error("Cannot create SD directory");
    }
}

void finish(std::ofstream& file) {
    file.close();
    if (!file) {
        throw std::runtime_error("Cannot write device report to SD");
    }
}

template <typename T> void field(std::ofstream& file, const char* label, std::optional<T> value) {
    file << label << '=';
    if (value) {
        file << *value;
    } else {
        file << "unavailable";
    }
    file << '\n';
}

class ScalarLinear final : public st::LinearBackend {
  public:
    bool forward(const float* x, const float* w, float* y, std::size_t rows, std::size_t input,
                 std::size_t output) override {
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t j = 0; j < output; ++j) {
                float sum = 0;
                for (std::size_t k = 0; k < input; ++k) {
                    sum += x[row * input + k] * w[k * output + j];
                }
                y[row * output + j] = sum;
            }
        }
        return true;
    }

    bool backward(const float* x, const float* w, const float* dy, float* dx, float* dw,
                  std::size_t rows, std::size_t input, std::size_t output) override {
        std::fill_n(dx, rows * input, 0.0f);
        std::fill_n(dw, input * output, 0.0f);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t k = 0; k < input; ++k) {
                for (std::size_t j = 0; j < output; ++j) {
                    const float grad = dy[row * output + j];
                    dx[row * input + k] += grad * w[k * output + j];
                    dw[k * output + j] += grad * x[row * input + k];
                }
            }
        }
        return true;
    }
};

double run(std::ofstream& file, const char* backend_name, st::LinearBackend* backend) {
    constexpr unsigned steps = 20;
    st::Model model({}, 23);
    model.set_linear_backend(backend);
    const std::string_view text = "blue train rolls!";
    const std::vector<std::uint16_t> tokens(text.begin(), text.end());
    std::uint64_t peak = 0;
    std::optional<float> initial;
    float loss = 0;
    double seconds = 0;
    for (unsigned step = 0; step < steps; ++step) {
        const auto start = Clock::now();
        loss = model.train(tokens);
        seconds += std::chrono::duration<double>(Clock::now() - start).count();
        initial = initial.value_or(loss);
        u64 used = 0;
        if (R_SUCCEEDED(svcGetInfo(&used, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0))) {
            peak = std::max(peak, static_cast<std::uint64_t>(used));
        }
    }
    const double rate = seconds > 0 ? (steps * (tokens.size() - 1)) / seconds : 0;
    file << backend_name << ",23,256,16,32,4,64,1," << steps << ',' << seconds * 1000 / steps << ','
         << rate << ',' << *initial << ',' << loss << ',';
    if (peak) {
        file << peak;
    }
    file << '\n';
    return rate;
}

void benchmark_sd() {
    char name[] = "sdmc:/switch/SwitchTrainNX/benchmarks/.sdtest-XXXXXX";
    const int fd = mkstemp(name);
    if (fd < 0) {
        throw std::runtime_error("Cannot create SD benchmark scratch file");
    }
    struct ScratchFile {
        const char* path;
        ~ScratchFile() { std::remove(path); }
    } scratch{name};
    const std::unique_ptr<std::FILE, decltype(&std::fclose)> data(fdopen(fd, "w+b"), std::fclose);
    if (!data) {
        close(fd);
        throw std::runtime_error("Cannot open SD benchmark scratch file");
    }
    constexpr std::size_t sample_bytes = 256 * 1024;
    std::vector<unsigned char> expected(sample_bytes), observed(sample_bytes);
    std::uint32_t pattern = 0x13572468;
    for (auto& byte : expected) {
        pattern = pattern * 1664525u + 1013904223u;
        byte = static_cast<unsigned char>(pattern >> 24);
    }
    const auto write_start = Clock::now();
    if (std::fwrite(expected.data(), 1, expected.size(), data.get()) != expected.size() ||
        std::fflush(data.get()) != 0 || fsync(fd) != 0) {
        throw std::runtime_error("SD benchmark write or sync failed");
    }
    const auto write_time = Clock::now() - write_start;
    if (std::fseek(data.get(), 0, SEEK_SET) != 0) {
        throw std::runtime_error("SD benchmark seek failed");
    }
    const auto read_start = Clock::now();
    const auto read_size = std::fread(observed.data(), 1, observed.size(), data.get());
    const auto read_time = Clock::now() - read_start;
    if (read_size != expected.size() || observed != expected) {
        throw std::runtime_error("SD benchmark sample did not round-trip");
    }
    std::ofstream file(std::string(benchmarks) + "/sd.csv", std::ios::trunc);
    file << "bytes,write_and_sync_ms,immediate_read_ms\n"
         << sample_bytes << ',' << std::chrono::duration<double, std::milli>(write_time).count()
         << ',' << std::chrono::duration<double, std::milli>(read_time).count() << '\n';
    finish(file);
}

} // namespace

void write_device_diagnostics(bool applet, bool gpu_enabled, std::optional<std::uint64_t> total,
                              std::optional<std::uint64_t> used, std::optional<unsigned> battery,
                              std::optional<int> temperature, std::string_view self_test) {
    make_directory(home);
    make_directory(logs);
    std::ofstream file(std::string(logs) + "/diagnostics.txt", std::ios::trunc);
    file << "version=" STNX_VERSION "\nmode=" << (applet ? "applet" : "application")
         << "\nbackend=" << (gpu_enabled ? "deko3d+CPU" : "CPU") << "\ncpu_self_test=" << self_test
         << '\n';
    field(file, "gpu_parity", gpu_enabled ? std::optional<const char*>("passed") : std::nullopt);
    field(file, "process_memory_total_bytes", total);
    field(file, "process_memory_mapped_bytes", used);
    field(file, "battery_percent", battery);
    field(file, "soc_temperature_c", temperature);
    field(file, "model_memory_budget_bytes",
          std::optional<std::size_t>(model_memory_budget(applet, total, gpu_enabled)));
    finish(file);
}

std::string run_device_benchmarks(st::LinearBackend* gpu) {
    make_directory(home);
    make_directory(benchmarks);
    std::ofstream file(std::string(benchmarks) + "/training.csv", std::ios::trunc);
    if (!file) {
        throw std::runtime_error("Cannot create benchmark CSV");
    }
    file << std::setprecision(std::numeric_limits<float>::max_digits10);
    file << "backend,seed,vocab,context,width,heads,hidden,layers,steps,ms_per_step,"
            "tokens_per_second,initial_loss,final_loss,observed_mapped_ram_peak_bytes\n";
    ScalarLinear scalar;
    (void)run(file, "scalar-linear", &scalar);
    const auto cpu = run(file, "neon", nullptr);
    if (gpu) {
        (void)run(file, "deko3d+cpu", gpu);
    }
    finish(file);
    benchmark_sd();
    return std::to_string(static_cast<unsigned long>(cpu)) + " tokens/s (NEON)";
}

} // namespace studio
