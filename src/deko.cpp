#include "st/deko.hpp"

#include "../tests/deko_parity.hpp"

#include <deko3d.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace st {
namespace {

constexpr std::uint32_t allocation_bytes = 4 * 1024 * 1024;
constexpr std::uint32_t command_bytes = 0x10000;
constexpr std::uint32_t buffer_alignment = DK_UNIFORM_BUF_ALIGNMENT;
constexpr std::uint32_t data_flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuUncached;

std::uint32_t align_buffer(std::uint32_t bytes) {
    return (bytes + buffer_alignment - 1) & ~(buffer_alignment - 1);
}

struct ShaderHeader {
    std::array<char, 4> magic;
    std::uint32_t header_bytes;
    std::uint32_t control_bytes;
    std::uint32_t code_bytes;
    std::uint32_t programs_offset;
    std::uint32_t program_count;
};

struct Dispatch {
    std::uint32_t rows, columns, inner, transpose;
};

class DekoLinear final : public LinearBackend {
  public:
    bool initialize() {
        const std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
            std::fopen("romfs:/linear.dksh", "rb"), std::fclose);
        ShaderHeader header{};
        constexpr std::array<char, 4> magic{'D', 'K', 'S', 'H'};
        if (!file || std::fread(&header, sizeof(header), 1, file.get()) != 1 ||
            header.magic != magic || header.header_bytes != sizeof(header) ||
            header.control_bytes < sizeof(header) || header.control_bytes > 0x10000 ||
            header.code_bytes == 0 || header.code_bytes > 0x10000 || header.program_count != 1 ||
            header.programs_offset < sizeof(header) ||
            header.programs_offset >= header.control_bytes)
            return false;

        device_ = dk::DeviceMaker{}.create();
        if (!device_)
            return false;
        code_ = dk::MemBlockMaker{device_, 0x10000}
                    .setFlags(DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached |
                              DkMemBlockFlags_Code)
                    .create();
        if (!code_)
            return false;

        std::vector<std::uint8_t> control(header.control_bytes);
        std::rewind(file.get());
        if (std::fread(control.data(), control.size(), 1, file.get()) != 1 ||
            std::fread(code_.getCpuAddr(), header.code_bytes, 1, file.get()) != 1)
            return false;
        dk::ShaderMaker{code_, 0}.setControl(control.data()).initialize(shader_);

        queue_ = dk::QueueMaker{device_}.setFlags(DkQueueFlags_Compute).create();
        data_ = dk::MemBlockMaker{device_, allocation_bytes}.setFlags(data_flags).create();
        command_memory_ = dk::MemBlockMaker{device_, command_bytes}
                              .setFlags(DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached)
                              .create();
        commands_ = dk::CmdBufMaker{device_}.create();
        return queue_ && data_ && command_memory_ && commands_ && linear_backend_parity(*this);
    }

    bool forward(const float* x, const float* w, float* y, std::size_t rows, std::size_t input,
                 std::size_t output) override {
        return gemm(x, w, y, rows, output, input, 0);
    }

    bool backward(const float* x, const float* w, const float* dy, float* dx, float* dw,
                  std::size_t rows, std::size_t input, std::size_t output) override {
        return gemm(dy, w, dx, rows, input, output, 2) && gemm(x, dy, dw, input, output, rows, 1);
    }

  private:
    bool gemm(const float* left, const float* right, float* result, std::size_t rows,
              std::size_t columns, std::size_t inner, std::uint32_t transpose) {
        if (queue_.isInErrorState() || rows == 0 || columns == 0 || inner == 0 || rows > 4096 ||
            columns > 4096 || inner > 4096)
            return false;
        const auto left_bytes = static_cast<std::uint32_t>(rows * inner * sizeof(float));
        const auto right_bytes = static_cast<std::uint32_t>(inner * columns * sizeof(float));
        const auto result_bytes = static_cast<std::uint32_t>(rows * columns * sizeof(float));
        const std::uint32_t left_offset = buffer_alignment;
        const std::uint32_t right_offset = left_offset + align_buffer(left_bytes);
        const std::uint32_t result_offset = right_offset + align_buffer(right_bytes);
        if (result_offset + result_bytes > allocation_bytes)
            return false;

        const Dispatch params{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns),
                              static_cast<std::uint32_t>(inner), transpose};
        auto* cpu = static_cast<std::uint8_t*>(data_.getCpuAddr());
        const auto gpu = data_.getGpuAddr();
        std::memcpy(cpu, &params, sizeof(params));
        std::memcpy(cpu + left_offset, left, left_bytes);
        std::memcpy(cpu + right_offset, right, right_bytes);

        commands_.clear();
        commands_.addMemory(command_memory_, 0, command_bytes);
        commands_.barrier(DkBarrier_None, DkInvalidateFlags_Shader);
        commands_.bindShaders(DkStageFlag_Compute, {&shader_});
        commands_.bindUniformBuffer(DkStage_Compute, 0, gpu, buffer_alignment);
        commands_.bindStorageBuffer(DkStage_Compute, 0, gpu + left_offset, left_bytes);
        commands_.bindStorageBuffer(DkStage_Compute, 1, gpu + right_offset, right_bytes);
        commands_.bindStorageBuffer(DkStage_Compute, 2, gpu + result_offset, result_bytes);
        commands_.dispatchCompute((params.columns + 7) / 8, (params.rows + 7) / 8, 1);
        queue_.submitCommands(commands_.finishList());
        queue_.waitIdle();
        if (queue_.isInErrorState())
            return false;
        std::memcpy(result, cpu + result_offset, result_bytes);
        return true;
    }

    dk::UniqueDevice device_;
    dk::UniqueMemBlock code_;
    dk::UniqueMemBlock data_;
    dk::UniqueMemBlock command_memory_;
    dk::UniqueQueue queue_;
    dk::UniqueCmdBuf commands_;
    dk::Shader shader_{};
};

} // namespace

std::unique_ptr<LinearBackend> make_deko_backend() {
    auto backend = std::make_unique<DekoLinear>();
    if (!backend->initialize())
        return nullptr;
    return backend;
}

} // namespace st
