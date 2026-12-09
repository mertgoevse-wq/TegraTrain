#include "st/train.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace st {
namespace {

using Buffer = std::vector<float>;
using Index = std::size_t;
using Tokens = std::vector<std::uint16_t>;

constexpr float norm_epsilon = 1E-5F;

struct Layer {
    Index norm1;
    Index qkv;
    Index project;
    Index norm2;
    Index up;
    Index down;
};

struct Layout {
    explicit Layout(const Config& c) {
        const Index d = c.width;
        const Index m = c.hidden;
        tokens = reserve(c.vocab * d);
        positions = reserve(c.context * d);
        layers.reserve(c.layers);
        for (Index i = 0; i < c.layers; ++i) {
            layers.push_back({reserve(d), reserve(3 * d * d), reserve(d * d), reserve(d),
                              reserve(d * m), reserve(m * d)});
        }
        norm = reserve(d);
        head = reserve(d * c.vocab);
    }

    Index reserve(Index count) {
        const Index offset = size;
        size += count;
        return offset;
    }

    Index size = 0;
    Index tokens;
    Index positions;
    std::vector<Layer> layers;
    Index norm;
    Index head;
};

struct LayerCache {
    Buffer input;
    Buffer norm1;
    Buffer qkv;
    Buffer attention;
    Buffer probabilities;
    Buffer residual;
    Buffer norm2;
    Buffer expanded;
    Buffer activated;
};

struct Tape {
    std::vector<LayerCache> layers;
    Buffer residual;
    Buffer normalized;
    Buffer logits;
};

struct Adaptation {
    const float* selected;
    const float* a;
    const float* b;
    float* da;
    float* db;
    Index rank;
    float scale;
};

struct Projections {
    Projections(LinearBackend* backend, const Adaptation* adapter = nullptr)
        : backend(backend), adapter(adapter) {}

    LinearBackend* backend;
    const Adaptation* adapter;
};

struct Matrix {
    Index input;
    Index output;
    Index offset;
};

Matrix adapter_matrix(const Config& c, const AdapterConfig& a, const Layout& layout) {
    if (a.target == AdapterTarget::Output && a.layer == 0) {
        return {c.width, c.vocab, layout.head};
    }
    if (a.layer < c.layers) {
        const auto& layer = layout.layers[a.layer];
        switch (a.target) {
        case AdapterTarget::Qkv:
            return {c.width, 3 * c.width, layer.qkv};
        case AdapterTarget::AttentionOutput:
            return {c.width, c.width, layer.project};
        case AdapterTarget::FeedForwardUp:
            return {c.width, c.hidden, layer.up};
        case AdapterTarget::FeedForwardDown:
            return {c.hidden, c.width, layer.down};
        case AdapterTarget::Output:
            break;
        }
    }
    throw std::invalid_argument("invalid LoRA target");
}

Matrix validated_matrix(const Config& c, const AdapterConfig& a) {
    Model::parameter_count(c);
    const Matrix selected = adapter_matrix(c, a, Layout(c));
    if (a.rank < 1 || a.rank > 64 || a.rank > selected.input || a.rank > selected.output ||
        !(std::isfinite(a.alpha) && a.alpha > 0)) {
        throw std::invalid_argument("invalid LoRA rank or alpha");
    }
    return selected;
}

Adaptation make_adaptation(const Matrix& matrix, const AdapterConfig& config, const Buffer& base,
                           const Buffer& weights, Buffer* gradient = nullptr) {
    const Index a_size = matrix.input * config.rank;
    return {base.data() + matrix.offset,
            weights.data(),
            weights.data() + a_size,
            gradient ? gradient->data() : nullptr,
            gradient ? gradient->data() + a_size : nullptr,
            config.rank,
            config.alpha / static_cast<float>(config.rank)};
}

float dot(const float* a, const float* b, Index size) {
    Index i = 0;
    float sum = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t partial = vdupq_n_f32(0);
    for (; i + 4 <= size; i += 4) {
        partial = vfmaq_f32(partial, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum = vaddvq_f32(partial);
#endif
    for (; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void add_scaled(float* dest, const float* source, float scale, Index size) {
    Index i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 4 <= size; i += 4) {
        vst1q_f32(dest + i, vfmaq_n_f32(vld1q_f32(dest + i), vld1q_f32(source + i), scale));
    }
#endif
    for (; i < size; ++i) {
        dest[i] += scale * source[i];
    }
}

Buffer linear_base(const Buffer& x, const float* w, Index rows, Index input, Index output,
                   LinearBackend* backend) {
    Buffer y(rows * output);
    if (backend && backend->forward(x.data(), w, y.data(), rows, input, output)) {
        return y;
    }
    std::fill(y.begin(), y.end(), 0.0F);
    for (Index r = 0; r < rows; ++r) {
        for (Index i = 0; i < input; ++i) {
            add_scaled(y.data() + r * output, w + i * output, x[r * input + i], output);
        }
    }
    return y;
}

Buffer linear(const Buffer& x, const float* w, Index rows, Index input, Index output,
              Projections projections) {
    auto y = linear_base(x, w, rows, input, output, projections.backend);
    const auto* a = projections.adapter;
    if (a && w == a->selected) {
        const auto low = linear_base(x, a->a, rows, input, a->rank, nullptr);
        const auto delta = linear_base(low, a->b, rows, a->rank, output, nullptr);
        add_scaled(y.data(), delta.data(), a->scale, y.size());
    }
    return y;
}

Buffer linear_base_backward(const Buffer& x, const float* w, const Buffer& dy, float* dw,
                            Index rows, Index input, Index output, LinearBackend* backend) {
    Buffer dx(rows * input);
    if (backend && dw &&
        backend->backward(x.data(), w, dy.data(), dx.data(), dw, rows, input, output)) {
        return dx;
    }
    if (dw) {
        std::fill_n(dw, input * output, 0.0F);
    }
    for (Index r = 0; r < rows; ++r) {
        const auto* upstream = dy.data() + r * output;
        for (Index i = 0; i < input; ++i) {
            dx[r * input + i] = dot(upstream, w + i * output, output);
            if (dw) {
                add_scaled(dw + i * output, upstream, x[r * input + i], output);
            }
        }
    }
    return dx;
}

Buffer linear_backward(const Buffer& x, const float* w, const Buffer& dy, float* dw, Index rows,
                       Index input, Index output, Projections projections) {
    auto dx = linear_base_backward(x, w, dy, dw, rows, input, output, projections.backend);
    const auto* a = projections.adapter;
    if (a && w == a->selected) {
        const auto low = linear_base(x, a->a, rows, input, a->rank, nullptr);
        const auto dl = linear_base_backward(low, a->b, dy, a->db, rows, a->rank, output, nullptr);
        const auto delta = linear_base_backward(x, a->a, dl, a->da, rows, input, a->rank, nullptr);
        add_scaled(dx.data(), delta.data(), a->scale, dx.size());
        std::transform(a->da, a->da + input * a->rank, a->da,
                       [&](float g) { return a->scale * g; });
        std::transform(a->db, a->db + output * a->rank, a->db,
                       [&](float g) { return a->scale * g; });
    }
    return dx;
}

float inverse_rms(const float* x, Index width) {
    return 1.0F / std::sqrt(dot(x, x, width) / static_cast<float>(width) + norm_epsilon);
}

Buffer rms_norm(const Buffer& x, const float* weight, Index rows, Index width) {
    Buffer y(x.size());
    for (Index r = 0; r < rows; ++r) {
        const Index row = r * width;
        const float scale = inverse_rms(x.data() + row, width);
        for (Index i = 0; i < width; ++i) {
            y[row + i] = x[row + i] * scale * weight[i];
        }
    }
    return y;
}

Buffer rms_backward(const Buffer& x, const Buffer& dy, const float* weight, float* dw, Index rows,
                    Index width) {
    Buffer dx(x.size());
    for (Index r = 0; r < rows; ++r) {
        const Index row = r * width;
        const float scale = inverse_rms(x.data() + row, width);
        float weighted_dot = 0;
        for (Index i = 0; i < width; ++i) {
            const float normalized = x[row + i] * scale;
            if (dw) {
                dw[i] += normalized * dy[row + i];
            }
            dx[row + i] = dy[row + i] * weight[i];
            weighted_dot += dx[row + i] * normalized;
        }
        weighted_dot /= static_cast<float>(width);
        for (Index i = 0; i < width; ++i) {
            dx[row + i] = (dx[row + i] - x[row + i] * scale * weighted_dot) * scale;
        }
    }
    return dx;
}

constexpr float gelu_scale = 0.79788456F;
constexpr float gelu_cubic = 0.044715F;

float gelu_tanh(float x) { return std::tanh(gelu_scale * x * (1.0F + gelu_cubic * x * x)); }

float gelu(float x) { return 0.5F * x * (1.0F + gelu_tanh(x)); }

float gelu_derivative(float x) {
    const float t = gelu_tanh(x);
    return 0.5F * (1.0F + t + x * (1.0F - t * t) * gelu_scale * (1.0F + 3 * gelu_cubic * x * x));
}

Buffer attend(const Buffer& qkv, Buffer& probabilities, Index rows, Index width, Index heads) {
    const Index channels = width / heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(channels));
    probabilities.resize(heads * rows * rows);
    Buffer y(rows * width);
    for (Index h = 0; h < heads; ++h) {
        const Index offset = h * channels;
        for (Index r = 0; r < rows; ++r) {
            const auto* query = qkv.data() + r * 3 * width + offset;
            auto* p = probabilities.data() + (h * rows + r) * rows;
            float peak = -std::numeric_limits<float>::infinity();
            for (Index s = 0; s <= r; ++s) {
                const auto* key = qkv.data() + s * 3 * width + width + offset;
                p[s] = dot(query, key, channels) * scale;
                peak = std::max(peak, p[s]);
            }
            float total = 0;
            for (Index s = 0; s <= r; ++s) {
                p[s] = std::exp(p[s] - peak);
                total += p[s];
            }
            for (Index s = 0; s <= r; ++s) {
                p[s] /= total;
                const auto* value = qkv.data() + s * 3 * width + 2 * width + offset;
                add_scaled(y.data() + r * width + offset, value, p[s], channels);
            }
        }
    }
    return y;
}

Buffer attend_backward(const LayerCache& cache, const Buffer& dy, Index rows, Index width,
                       Index heads) {
    const Index channels = width / heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(channels));
    Buffer dx(cache.qkv.size());
    Buffer dp(rows);
    for (Index h = 0; h < heads; ++h) {
        const Index offset = h * channels;
        for (Index r = 0; r < rows; ++r) {
            const Index query = r * 3 * width + offset;
            const auto* upstream = dy.data() + r * width + offset;
            const auto* p = cache.probabilities.data() + (h * rows + r) * rows;
            float mean = 0;
            for (Index s = 0; s <= r; ++s) {
                const Index value = s * 3 * width + 2 * width + offset;
                dp[s] = dot(upstream, cache.qkv.data() + value, channels);
                mean += p[s] * dp[s];
                add_scaled(dx.data() + value, upstream, p[s], channels);
            }
            for (Index s = 0; s <= r; ++s) {
                const Index key = s * 3 * width + width + offset;
                const float ds = scale * p[s] * (dp[s] - mean);
                add_scaled(dx.data() + query, cache.qkv.data() + key, ds, channels);
                add_scaled(dx.data() + key, cache.qkv.data() + query, ds, channels);
            }
        }
    }
    return dx;
}

Tape run_forward(const Config& c, const Layout& layout, const Buffer& parameter, const Tokens& ids,
                 Index rows, Projections backend) {
    const Index d = c.width;
    const auto* w = parameter.data();
    Tape tape;
    Buffer x(rows * d);
    for (Index r = 0; r < rows; ++r) {
        const auto* embedding = w + layout.tokens + ids[r] * d;
        const auto* position = w + layout.positions + r * d;
        std::transform(embedding, embedding + d, position, x.data() + r * d, std::plus<float>{});
    }
    tape.layers.reserve(c.layers);
    for (const auto& layer : layout.layers) {
        LayerCache cache;
        cache.input = std::move(x);
        cache.norm1 = rms_norm(cache.input, w + layer.norm1, rows, d);
        cache.qkv = linear(cache.norm1, w + layer.qkv, rows, d, 3 * d, backend);
        cache.attention = attend(cache.qkv, cache.probabilities, rows, d, c.heads);
        cache.residual = linear(cache.attention, w + layer.project, rows, d, d, backend);
        add_scaled(cache.residual.data(), cache.input.data(), 1, cache.input.size());
        cache.norm2 = rms_norm(cache.residual, w + layer.norm2, rows, d);
        cache.expanded = linear(cache.norm2, w + layer.up, rows, d, c.hidden, backend);
        cache.activated.resize(cache.expanded.size());
        std::transform(cache.expanded.begin(), cache.expanded.end(), cache.activated.begin(), gelu);
        x = linear(cache.activated, w + layer.down, rows, c.hidden, d, backend);
        add_scaled(x.data(), cache.residual.data(), 1, x.size());
        tape.layers.push_back(std::move(cache));
    }
    tape.residual = std::move(x);
    tape.normalized = rms_norm(tape.residual, w + layout.norm, rows, d);
    tape.logits = linear(tape.normalized, w + layout.head, rows, d, c.vocab, backend);
    return tape;
}

float cross_entropy(Buffer& logits, const Tokens& ids, Index vocab, bool backward) {
    const Index rows = ids.size() - 1;
    double loss = 0;
    const float scale = 1.0F / static_cast<float>(rows);
    for (Index r = 0; r < rows; ++r) {
        float* row = logits.data() + r * vocab;
        const auto target = ids[r + 1];
        const float peak = *std::max_element(row, row + vocab);
        float sum = 0;
        for (Index i = 0; i < vocab; ++i) {
            sum += std::exp(row[i] - peak);
        }
        loss += static_cast<double>(peak) - row[target] + std::log(sum);
        if (backward) {
            for (Index i = 0; i < vocab; ++i) {
                row[i] = std::exp(row[i] - peak) * (scale / sum);
            }
            row[target] -= scale;
        }
    }
    const float result = static_cast<float>(loss / static_cast<double>(rows));
    if (!std::isfinite(result)) {
        throw std::runtime_error("non-finite training loss");
    }
    return result;
}

void run_backward(const Config& c, const Layout& layout, const Buffer& parameter, const Tokens& ids,
                  const Tape& tape, Buffer* gradient, Projections backend) {
    const Index rows = ids.size() - 1;
    const Index d = c.width;
    const auto* w = parameter.data();
    const auto g = [&](Index offset) { return gradient ? gradient->data() + offset : nullptr; };
    const auto dnorm = linear_backward(tape.normalized, w + layout.head, tape.logits,
                                       g(layout.head), rows, d, c.vocab, backend);
    if (backend.adapter && backend.adapter->selected == w + layout.head) {
        return;
    }
    auto dx = rms_backward(tape.residual, dnorm, w + layout.norm, g(layout.norm), rows, d);
    for (Index i = c.layers; i > 0; --i) {
        const auto& layer = layout.layers[i - 1];
        const auto& cache = tape.layers[i - 1];
        auto dgelu = linear_backward(cache.activated, w + layer.down, dx, g(layer.down), rows,
                                     c.hidden, d, backend);
        for (Index j = 0; j < dgelu.size(); ++j) {
            dgelu[j] *= gelu_derivative(cache.expanded[j]);
        }
        const auto dn2 = linear_backward(cache.norm2, w + layer.up, dgelu, g(layer.up), rows, d,
                                         c.hidden, backend);
        auto dr = rms_backward(cache.residual, dn2, w + layer.norm2, g(layer.norm2), rows, d);
        add_scaled(dr.data(), dx.data(), 1, dr.size());
        const auto da = linear_backward(cache.attention, w + layer.project, dr, g(layer.project),
                                        rows, d, d, backend);
        const auto dqkv = attend_backward(cache, da, rows, d, c.heads);
        const auto dn1 = linear_backward(cache.norm1, w + layer.qkv, dqkv, g(layer.qkv), rows, d,
                                         3 * d, backend);
        dx = rms_backward(cache.input, dn1, w + layer.norm1, g(layer.norm1), rows, d);
        add_scaled(dx.data(), dr.data(), 1, dx.size());
    }
    if (gradient) {
        for (Index r = 0; r < rows; ++r) {
            add_scaled(g(layout.tokens + ids[r] * d), dx.data() + r * d, 1, d);
            add_scaled(g(layout.positions + r * d), dx.data() + r * d, 1, d);
        }
    }
}

void validate_tokens(const Config& config, const Tokens& tokens, Index min, Index max) {
    if (tokens.size() < min || tokens.size() > max ||
        std::any_of(tokens.begin(), tokens.end(), [&](auto id) { return id >= config.vocab; })) {
        throw std::invalid_argument("invalid token sequence length or vocabulary ID");
    }
}

void check_budget(const Config& config, Index budget) {
    if (Model::required_bytes(config) > budget) {
        throw std::invalid_argument("model and training buffers exceed the memory budget");
    }
}

void validate_state(const State& state, Index count) {
    const auto finite = [](float x) { return std::isfinite(x); };
    const auto variance = [](float x) { return x >= 0 && std::isfinite(x); };
    if (state.weights.size() != count || state.first.size() != count ||
        state.second.size() != count ||
        !std::all_of(state.weights.begin(), state.weights.end(), finite) ||
        !std::all_of(state.first.begin(), state.first.end(), finite) ||
        !std::all_of(state.second.begin(), state.second.end(), variance)) {
        throw std::invalid_argument("checkpoint state has an invalid shape or value");
    }
}

void initialize(float* begin, Index count, Index input_width, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const float scale = std::sqrt(3.0F / static_cast<float>(input_width));
    for (Index i = 0; i < count; ++i) {
        const auto bits = static_cast<std::uint32_t>(rng()) >> 8;
        begin[i] = (2.0F * static_cast<float>(bits) / 16777216.0F - 1.0F) * scale;
    }
}

void check_logits(const Buffer& logits) {
    if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("non-finite model logits");
    }
}

std::uint16_t select_token(const float* logits, Index vocab, const Tokens& history,
                           const GenerationOptions& options, std::mt19937& rng) {
    std::vector<bool> used;
    if (options.repetition_penalty != 1) {
        used.resize(vocab);
        for (const auto id : history) {
            used[id] = true;
        }
    }
    const auto score = [&](Index id) -> double {
        const double raw = logits[id];
        if (used.empty() || !used[id]) {
            return raw;
        }
        return raw < 0 ? raw * options.repetition_penalty : raw / options.repetition_penalty;
    };
    if (options.temperature == 0) {
        Index best = 0;
        for (Index i = 1; i < vocab; ++i) {
            if (score(i) > score(best)) {
                best = i;
            }
        }
        return static_cast<std::uint16_t>(best);
    }
    std::vector<std::uint32_t> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0U);
    const Index limit = options.top_k == 0 ? vocab : std::min<Index>(options.top_k, vocab);
    std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(limit), ids.end(),
                      [&](auto a, auto b) {
                          const double a_score = score(a);
                          const double b_score = score(b);
                          return a_score == b_score ? a < b : a_score > b_score;
                      });
    std::vector<double> probabilities(limit);
    const double peak = score(ids[0]);
    double total = 0;
    for (Index i = 0; i < limit; ++i) {
        probabilities[i] = std::exp((score(ids[i]) - peak) / options.temperature);
        total += probabilities[i];
    }
    const double nucleus = total * options.top_p;
    double retained = probabilities.front();
    Index kept = 1;
    for (; kept < limit && retained < nucleus; ++kept) {
        retained += probabilities[kept];
    }
    double pick = static_cast<double>(rng()) / 4294967296.0 * retained;
    for (Index i = 0; i < kept - 1; ++i) {
        if (pick < probabilities[i]) {
            return static_cast<std::uint16_t>(ids[i]);
        }
        pick -= probabilities[i];
    }
    return static_cast<std::uint16_t>(ids[kept - 1]);
}

template <class NextLogits>
Tokens generate_tokens(const Config& config, const Tokens& prompt, Index new_tokens,
                       const GenerationOptions& options, NextLogits get_logits) {
    constexpr Index max_tokens = 4096;
    validate_tokens(config, prompt, 1, max_tokens);
    if (!(std::isfinite(options.temperature) && options.temperature >= 0.0F &&
          options.top_p > 0.0F && options.top_p <= 1.0F &&
          std::isfinite(options.repetition_penalty) && options.repetition_penalty >= 1.0F)) {
        throw std::invalid_argument("invalid generation settings");
    }
    if (new_tokens > max_tokens - prompt.size()) {
        throw std::invalid_argument("generation exceeds maximum output length");
    }
    Tokens result = prompt;
    result.reserve(prompt.size() + new_tokens);
    std::mt19937 rng(options.seed);
    for (Index i = 0; i < new_tokens; ++i) {
        const auto rows = std::min(result.size(), static_cast<Index>(config.context));
        const Tokens window(result.end() - static_cast<Tokens::difference_type>(rows),
                            result.end());
        const auto logits = get_logits(window);
        result.push_back(select_token(logits.data() + (rows - 1) * config.vocab, config.vocab,
                                      result, options, rng));
    }
    return result;
}

void update(State& state, const Buffer& gradient, const Options& options) {
    if (state.step == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("training step counter exhausted");
    }
    double squared_norm = 0;
    for (const float value : gradient) {
        squared_norm += static_cast<double>(value) * value;
    }
    if (!std::isfinite(squared_norm)) {
        throw std::runtime_error("non-finite gradient");
    }
    const double norm = std::sqrt(squared_norm);
    const float clip = options.clip_norm > 0 && norm > options.clip_norm
                           ? static_cast<float>(options.clip_norm / norm)
                           : 1.0F;
    State next = state;
    ++next.step;
    const bool adam = options.optimizer == Optimizer::Adam || options.optimizer == Optimizer::AdamW;
    const double correction1 = 1 - std::pow(options.beta1, static_cast<double>(next.step));
    const double correction2 = 1 - std::pow(options.beta2, static_cast<double>(next.step));
    for (Index i = 0; i < gradient.size(); ++i) {
        const float weight = state.weights[i];
        const bool decoupled = options.optimizer == Optimizer::AdamW;
        const float g = clip * gradient[i] + (decoupled ? 0.0F : options.weight_decay * weight);
        double direction = g;
        if (adam) {
            next.first[i] = options.beta1 * state.first[i] + (1 - options.beta1) * g;
            next.second[i] = options.beta2 * state.second[i] + (1 - options.beta2) * g * g;
            const double moment = next.first[i] / correction1;
            const double variance = next.second[i] / correction2;
            direction = moment / (std::sqrt(variance) + options.epsilon);
        } else if (options.optimizer == Optimizer::Momentum) {
            next.first[i] = options.beta1 * state.first[i] + g;
            direction = next.first[i];
        }
        if (decoupled) {
            direction += options.weight_decay * weight;
        }
        next.weights[i] = static_cast<float>(weight - options.learning_rate * direction);
        if (!std::isfinite(next.weights[i]) || !std::isfinite(next.first[i]) ||
            !std::isfinite(next.second[i])) {
            throw std::runtime_error("non-finite optimizer update");
        }
    }
    state = std::move(next);
}

} // namespace

void validate_options(const Options& o) {
    if (!(std::isfinite(o.learning_rate) && o.learning_rate > 0 && std::isfinite(o.weight_decay) &&
          o.weight_decay >= 0 && std::isfinite(o.clip_norm) && o.clip_norm >= 0 && o.beta1 >= 0 &&
          o.beta1 < 1 && o.beta2 >= 0 && o.beta2 < 1 && std::isfinite(o.epsilon) && o.epsilon > 0 &&
          o.optimizer >= Optimizer::Sgd && o.optimizer <= Optimizer::AdamW)) {
        throw std::invalid_argument("invalid training optimizer options");
    }
}

float scheduled_learning_rate(float base_rate, std::uint64_t step, const LearningRateSchedule& s) {
    const bool cosine = s.decay == LearningRateDecay::Cosine;
    if (!(std::isfinite(base_rate) && base_rate > 0 && s.final_fraction > 0 &&
          s.final_fraction <= 1 && (cosine || s.decay == LearningRateDecay::Constant)) ||
        (cosine && (s.total_steps <= s.warmup_steps || s.total_steps - s.warmup_steps < 2))) {
        throw std::invalid_argument("invalid learning rate schedule");
    }
    double fraction = 1.0;
    if (step < s.warmup_steps) {
        fraction = static_cast<double>(step + 1) / static_cast<double>(s.warmup_steps);
    } else if (cosine) {
        constexpr double pi = 3.14159265358979323846;
        const auto index = std::min(step, s.total_steps - 1) - s.warmup_steps;
        const auto range = s.total_steps - s.warmup_steps - 1;
        const auto progress = static_cast<double>(index) / static_cast<double>(range);
        const auto blend = 0.5 * (1 + std::cos(pi * progress));
        fraction = s.final_fraction + (1 - static_cast<double>(s.final_fraction)) * blend;
    }
    return std::max(std::numeric_limits<float>::denorm_min(),
                    static_cast<float>(base_rate * fraction));
}

std::size_t Model::parameter_count(const Config& c) {
    if (c.vocab < 2 || c.vocab > 65536 || c.context < 1 || c.context > 2048 || c.width < 1 ||
        c.width > 4096 || c.heads < 1 || c.width % c.heads != 0 || c.hidden < 1 ||
        c.hidden > 16384 || c.layers < 1 || c.layers > 32) {
        throw std::invalid_argument("invalid transformer configuration");
    }
    const std::uint64_t d = c.width;
    const std::uint64_t n =
        d * (2ULL * c.vocab + c.context + 1 + c.layers * (4 * d + 2ULL * c.hidden + 2));
    if (n > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("parameter count or memory size is not addressable");
    }
    return static_cast<Index>(n);
}

std::size_t Model::required_bytes(const Config& c) {
    const std::uint64_t n = parameter_count(c);
    const std::uint64_t d = c.width;
    const std::uint64_t s = c.context;
    const std::uint64_t layer_cache = s * (8 * d + 2ULL * c.hidden + c.heads * s);
    // Include weights and moments, gradients, transactional optimizer state, the
    // forward tape, backward scratch, per-layer allocation overhead and space for
    // bounded generation tokens.
    const std::uint64_t floats =
        7 * n + c.layers * layer_cache + s * (16 * d + 4ULL * c.hidden + c.vocab + 1);
    const std::uint64_t sampler_bytes = c.vocab * (sizeof(std::uint32_t) + sizeof(double) + 1);
    const std::uint64_t bytes = floats * sizeof(float) + sampler_bytes + 32 * 1024 + 512 * c.layers;
    if (bytes > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("model memory size is not addressable");
    }
    return static_cast<Index>(bytes);
}

Model::Model(Config config, std::uint32_t seed, std::size_t budget) : config_(config) {
    check_budget(config_, budget);
    const Layout layout(config_);
    state_ = {Buffer(layout.size), Buffer(layout.size), Buffer(layout.size), 0};
    initialize(state_.weights.data(), layout.size, config_.width, seed);
    for (const auto& layer : layout.layers) {
        std::fill_n(state_.weights.data() + layer.norm1, config_.width, 1.0F);
        std::fill_n(state_.weights.data() + layer.norm2, config_.width, 1.0F);
    }
    std::fill_n(state_.weights.data() + layout.norm, config_.width, 1.0F);
}

Model::Model(Config config, State state, std::size_t budget) : config_(config) {
    check_budget(config_, budget);
    restore(std::move(state));
}

void Model::restore(State state) {
    validate_state(state, parameter_count(config_));
    state_ = std::move(state);
}

float Model::train(const Tokens& tokens, const Options& options) {
    return train_sequences(&tokens, 1, options);
}

float Model::train_batch(const std::vector<Tokens>& sequences, const Options& options) {
    return train_sequences(sequences.data(), sequences.size(), options);
}

float Model::train_sequences(const Tokens* sequences, Index count, const Options& options) {
    validate_options(options);
    if (count < 1 || count > 1024) {
        throw std::invalid_argument("batch must contain between 1 and 1024 sequences");
    }
    Index total_targets = 0;
    for (Index i = 0; i < count; ++i) {
        validate_tokens(config_, sequences[i], 2, config_.context + 1);
        total_targets += sequences[i].size() - 1;
    }
    const Layout layout(config_);
    Buffer gradient(layout.size);
    double loss = 0;
    {
        Buffer scratch(count > 1 ? layout.size : 0);
        for (Index i = 0; i < count; ++i) {
            const auto& tokens = sequences[i];
            const Index targets = tokens.size() - 1;
            auto tape = run_forward(config_, layout, state_.weights, tokens, targets, backend_);
            loss += static_cast<double>(targets) *
                    cross_entropy(tape.logits, tokens, config_.vocab, true);
            Buffer& sequence_gradient = count == 1 ? gradient : scratch;
            std::fill(sequence_gradient.begin(), sequence_gradient.end(), 0.0F);
            run_backward(config_, layout, state_.weights, tokens, tape, &sequence_gradient,
                         backend_);
            if (count > 1) {
                const float fraction =
                    static_cast<float>(targets) / static_cast<float>(total_targets);
                add_scaled(gradient.data(), sequence_gradient.data(), fraction, gradient.size());
            }
        }
    }
    update(state_, gradient, options);
    return static_cast<float>(loss / static_cast<double>(total_targets));
}

float Model::loss(const Tokens& tokens) const {
    validate_tokens(config_, tokens, 2, config_.context + 1);
    const Layout layout(config_);
    auto tape = run_forward(config_, layout, state_.weights, tokens, tokens.size() - 1, backend_);
    return cross_entropy(tape.logits, tokens, config_.vocab, false);
}

std::vector<float> Model::logits(const Tokens& tokens) const {
    validate_tokens(config_, tokens, 1, config_.context);
    const Layout layout(config_);
    auto tape = run_forward(config_, layout, state_.weights, tokens, tokens.size(), backend_);
    check_logits(tape.logits);
    return std::move(tape.logits);
}

Tokens Model::generate(const Tokens& prompt, Index new_tokens,
                       const GenerationOptions& options) const {
    return generate_tokens(config_, prompt, new_tokens, options,
                           [&](const auto& tokens) { return logits(tokens); });
}

std::size_t Adapter::parameter_count(const Config& model, const AdapterConfig& adapter) {
    const auto matrix = validated_matrix(model, adapter);
    return adapter.rank * (matrix.input + matrix.output);
}

std::size_t Adapter::required_bytes(const Config& model, const AdapterConfig& adapter) {
    const auto matrix = validated_matrix(model, adapter);
    const std::uint64_t frozen_state = Model::parameter_count(model);
    const std::uint64_t trainable_state = adapter.rank * (matrix.input + matrix.output);
    const std::uint64_t extra_scratch =
        model.context * (matrix.input + matrix.output + 2 * adapter.rank);
    const std::uint64_t full = Model::required_bytes(model);
    const std::uint64_t bytes = full - 4 * frozen_state * sizeof(float) +
                                (7 * trainable_state + extra_scratch) * sizeof(float);
    if (bytes > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("LoRA memory size is not addressable");
    }
    return static_cast<Index>(bytes);
}

Adapter::Adapter(const Model& base, AdapterConfig config, std::uint32_t seed, std::size_t budget)
    : base_(&base), config_(config) {
    if (required_bytes(base.config(), config_) > budget) {
        throw std::invalid_argument("LoRA model and training buffers exceed the memory budget");
    }
    const auto matrix = adapter_matrix(base.config(), config_, Layout(base.config()));
    const Index size = config_.rank * (matrix.input + matrix.output);
    state_ = {Buffer(size), Buffer(size), Buffer(size), 0};
    initialize(state_.weights.data(), matrix.input * config_.rank, matrix.input, seed);
}

Adapter::Adapter(const Model& base, AdapterConfig config, State state, std::size_t budget)
    : base_(&base), config_(config) {
    if (required_bytes(base.config(), config_) > budget) {
        throw std::invalid_argument("LoRA model and training buffers exceed the memory budget");
    }
    restore(std::move(state));
}

void Adapter::restore(State state) {
    validate_state(state, parameter_count(base_->config(), config_));
    state_ = std::move(state);
}

float Adapter::train(const Tokens& tokens, const Options& options) {
    validate_options(options);
    const auto& c = base_->config();
    validate_tokens(c, tokens, 2, c.context + 1);
    const Layout layout(c);
    Buffer gradient(state_.weights.size());
    float loss = 0;
    {
        const auto& w = base_->state().weights;
        const auto a = make_adaptation(adapter_matrix(c, config_, layout), config_, w,
                                       state_.weights, &gradient);
        const Projections projections(base_->backend_, &a);
        auto tape = run_forward(c, layout, w, tokens, tokens.size() - 1, projections);
        loss = cross_entropy(tape.logits, tokens, c.vocab, true);
        run_backward(c, layout, w, tokens, tape, nullptr, projections);
    }
    update(state_, gradient, options);
    return loss;
}

float Adapter::loss(const Tokens& tokens) const {
    const auto& c = base_->config();
    validate_tokens(c, tokens, 2, c.context + 1);
    const Layout layout(c);
    const auto& w = base_->state().weights;
    const auto a = make_adaptation(adapter_matrix(c, config_, layout), config_, w, state_.weights);
    auto tape = run_forward(c, layout, w, tokens, tokens.size() - 1, {base_->backend_, &a});
    return cross_entropy(tape.logits, tokens, c.vocab, false);
}

std::vector<float> Adapter::logits(const Tokens& tokens) const {
    const auto& c = base_->config();
    validate_tokens(c, tokens, 1, c.context);
    const Layout layout(c);
    const auto& w = base_->state().weights;
    const auto a = make_adaptation(adapter_matrix(c, config_, layout), config_, w, state_.weights);
    auto tape = run_forward(c, layout, w, tokens, tokens.size(), {base_->backend_, &a});
    check_logits(tape.logits);
    return std::move(tape.logits);
}

Tokens Adapter::generate(const Tokens& prompt, Index new_tokens,
                         const GenerationOptions& options) const {
    return generate_tokens(base_->config(), prompt, new_tokens, options,
                           [&](const auto& tokens) { return logits(tokens); });
}

} // namespace st
