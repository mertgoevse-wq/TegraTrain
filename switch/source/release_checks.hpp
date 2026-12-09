#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace st {
class LinearBackend;
}

namespace studio {

inline constexpr std::uint64_t mebibyte = 1024 * 1024;
inline constexpr std::uint64_t gpu_memory_reserve = 5 * mebibyte;

inline std::size_t model_memory_budget(bool applet, std::optional<std::uint64_t> total,
                                       bool gpu_enabled) {
    const auto cap = (applet ? 6 : 48) * mebibyte;
    constexpr auto system_reserve = 32 * mebibyte;
    const auto available = total ? (*total > system_reserve ? *total - system_reserve : 0) : cap;
    const auto limit = std::min(cap, available);
    const auto gpu = gpu_enabled ? gpu_memory_reserve : 0;
    return limit > gpu ? static_cast<std::size_t>(limit - gpu) : 0;
}

void write_device_diagnostics(bool applet, bool gpu_enabled, std::optional<std::uint64_t> total,
                              std::optional<std::uint64_t> used, std::optional<unsigned> battery,
                              std::optional<int> temperature, std::string_view self_test);

// GPU runs only if the caller has already enabled it and passed device parity.
std::string run_device_benchmarks(st::LinearBackend* gpu);

} // namespace studio
