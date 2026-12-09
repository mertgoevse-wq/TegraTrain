#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace st {

struct Config {
    std::uint32_t vocab = 256;
    std::uint32_t context = 16;
    std::uint32_t width = 32;
    std::uint32_t heads = 4;
    std::uint32_t hidden = 64;
    std::uint32_t layers = 1;
};

enum class Optimizer { Sgd, Momentum, Adam, AdamW };

struct Options {
    float learning_rate = 0.003F;
    float weight_decay = 0.0F;
    float clip_norm = 1.0F;
    Optimizer optimizer = Optimizer::AdamW;
    float beta1 = 0.9F;
    float beta2 = 0.999F;
    float epsilon = 1E-8F;
};

void validate_options(const Options& options);

enum class LearningRateDecay { Constant, Cosine };

struct LearningRateSchedule {
    std::uint64_t warmup_steps = 0;
    std::uint64_t total_steps = 0;
    float final_fraction = 0.1F;
    LearningRateDecay decay = LearningRateDecay::Constant;
};

// completed_steps is the optimizer's step counter before the upcoming update.
float scheduled_learning_rate(float base_rate, std::uint64_t completed_steps,
                              const LearningRateSchedule& schedule = {});

struct GenerationOptions {
    float temperature = 0.0F; // Zero selects the highest adjusted logit.
    std::uint32_t top_k = 0;  // Zero keeps the whole vocabulary before top-p.
    float top_p = 1.0F;
    float repetition_penalty = 1.0F;
    std::uint32_t seed = 1;
};

struct State {
    std::vector<float> weights;
    std::vector<float> first;
    std::vector<float> second;
    std::uint64_t step = 0;
};

class LinearBackend {
  public:
    virtual ~LinearBackend() = default;

    // Buffers are contiguous row major: x[rows][input], w[input][output],
    // y[rows][output]. Write every output on success. Returning false calls the
    // CPU fallback.
    virtual bool forward(const float* x, const float* w, float* y, std::size_t rows,
                         std::size_t input, std::size_t output) = 0;
    virtual bool backward(const float* x, const float* w, const float* dy, float* dx, float* dw,
                          std::size_t rows, std::size_t input, std::size_t output) = 0;
};

class Model {
  public:
    static constexpr std::size_t default_budget = 64 * 1024 * 1024;
    static std::size_t parameter_count(const Config& config);
    static std::size_t required_bytes(const Config& config);

    explicit Model(Config config = {}, std::uint32_t seed = 1, std::size_t budget = default_budget);
    Model(Config config, State state, std::size_t budget = default_budget);

    const Config& config() const noexcept { return config_; }
    const State& state() const noexcept { return state_; }
    void restore(State state);

    // Non-owning. A configured backend must outlive the calls that use it.
    void set_linear_backend(LinearBackend* backend) noexcept { backend_ = backend; }

    // tokens contains both inputs and next-token targets, with 2 to context + 1
    // entries.
    float train(const std::vector<std::uint16_t>& tokens, const Options& options = {});
    float train_batch(const std::vector<std::vector<std::uint16_t>>& sequences,
                      const Options& options = {});
    float loss(const std::vector<std::uint16_t>& tokens) const;

    // Return one vocabulary row per input token.
    std::vector<float> logits(const std::vector<std::uint16_t>& tokens) const;

    // Return the prompt followed by generated tokens, using a sliding context window.
    std::vector<std::uint16_t> generate(const std::vector<std::uint16_t>& prompt,
                                        std::size_t new_tokens,
                                        const GenerationOptions& options = {}) const;

  private:
    friend class Adapter;

    float train_sequences(const std::vector<std::uint16_t>* sequences, std::size_t count,
                          const Options& options);

    Config config_;
    State state_;
    LinearBackend* backend_ = nullptr;
};

enum class AdapterTarget { Qkv, AttentionOutput, FeedForwardUp, FeedForwardDown, Output };

struct AdapterConfig {
    std::uint32_t rank = 4;
    float alpha = 8.0F;
    AdapterTarget target = AdapterTarget::Output;
    std::uint32_t layer = 0;
};

class Adapter {
  public:
    // Keep the referenced base model alive and unchanged for the adapter's lifetime.
    explicit Adapter(const Model& base, AdapterConfig config = {}, std::uint32_t seed = 1,
                     std::size_t budget = Model::default_budget);
    Adapter(const Model& base, AdapterConfig config, State state,
            std::size_t budget = Model::default_budget);
    Adapter(Model&& base, AdapterConfig config = {}, std::uint32_t seed = 1,
            std::size_t budget = Model::default_budget) = delete;
    Adapter(Model&& base, AdapterConfig config, State state,
            std::size_t budget = Model::default_budget) = delete;

    static std::size_t parameter_count(const Config& model, const AdapterConfig& adapter);
    static std::size_t required_bytes(const Config& model, const AdapterConfig& adapter);

    const Model& base_model() const noexcept { return *base_; }
    const AdapterConfig& adapter_config() const noexcept { return config_; }
    const State& state() const noexcept { return state_; }
    void restore(State state);

    float train(const std::vector<std::uint16_t>& tokens, const Options& options = {});
    float loss(const std::vector<std::uint16_t>& tokens) const;
    std::vector<float> logits(const std::vector<std::uint16_t>& tokens) const;
    std::vector<std::uint16_t> generate(const std::vector<std::uint16_t>& prompt,
                                        std::size_t new_tokens,
                                        const GenerationOptions& options = {}) const;

  private:
    const Model* base_;
    AdapterConfig config_;
    State state_;
};

} // namespace st
