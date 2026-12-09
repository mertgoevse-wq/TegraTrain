#include "st/deko.hpp"
#include "st/compute_layout.hpp"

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
static_assert(linear_alignment == DK_UNIFORM_BUF_ALIGNMENT);
constexpr std::uint32_t data_flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuUncached;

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
        const auto layout = linear_staging(rows, input, output, false, allocation_bytes);
        if (!layout || queue_.isInErrorState()) {
            return false;
        }
        upload(layout->input, x);
        upload(layout->weights, w);
        begin();
        dispatch(0, {u32(rows), u32(output), u32(input), 0}, layout->input, layout->weights,
                 layout->output);
        if (!submit()) {
            return false;
        }
        download(layout->output, y);
        return true;
    }

    bool backward(const float* x, const float* w, const float* dy, float* dx, float* dw,
                  std::size_t rows, std::size_t input, std::size_t output) override {
        const auto layout = linear_staging(rows, input, output, true, allocation_bytes);
        if (!layout || queue_.isInErrorState()) {
            return false;
        }
        upload(layout->input, x);
        upload(layout->weights, w);
        upload(layout->output, dy);
        begin();
        dispatch(0, {u32(rows), u32(input), u32(output), 2}, layout->output, layout->weights,
                 layout->grad_input);
        dispatch(linear_alignment, {u32(input), u32(output), u32(rows), 1}, layout->input,
                 layout->output, layout->grad_weights);
        if (!submit()) {
            return false;
        }
        download(layout->grad_input, dx);
        download(layout->grad_weights, dw);
        return true;
    }

  private:
    static std::uint32_t u32(std::size_t value) { return static_cast<std::uint32_t>(value); }

    std::uint8_t* cpu() { return static_cast<std::uint8_t*>(data_.getCpuAddr()); }

    void upload(LinearBuffer buffer, const float* source) {
        std::memcpy(cpu() + buffer.offset, source, buffer.size);
    }

    void download(LinearBuffer buffer, float* destination) {
        std::memcpy(destination, cpu() + buffer.offset, buffer.size);
    }

    void begin() {
        commands_.clear();
        commands_.addMemory(command_memory_, 0, command_bytes);
        commands_.barrier(DkBarrier_None, DkInvalidateFlags_Shader);
        commands_.bindShaders(DkStageFlag_Compute, {&shader_});
    }

    void dispatch(std::uint32_t uniform, const Dispatch& params, LinearBuffer left,
                  LinearBuffer right, LinearBuffer result) {
        const auto gpu = data_.getGpuAddr();
        std::memcpy(cpu() + uniform, &params, sizeof(params));
        commands_.bindUniformBuffer(DkStage_Compute, 0, gpu + uniform, linear_alignment);
        commands_.bindStorageBuffer(DkStage_Compute, 0, gpu + left.offset, left.size);
        commands_.bindStorageBuffer(DkStage_Compute, 1, gpu + right.offset, right.size);
        commands_.bindStorageBuffer(DkStage_Compute, 2, gpu + result.offset, result.size);
        commands_.dispatchCompute((params.columns + 7) / 8, (params.rows + 7) / 8, 1);
    }

    bool submit() {
        queue_.submitCommands(commands_.finishList());
        queue_.waitIdle();
        return !queue_.isInErrorState();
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
