#include "st/train.hpp"

#include <algorithm>
#include <array>
#include <chrono>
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
using Mask = std::vector<std::uint8_t>;
using Clock = std::chrono::steady_clock;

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
    bool recompute = false;
};

enum class TapeMode { Inference, Store, Recompute };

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
    Projections(LinearBackend* backend, const std::vector<Adaptation>* adapters = nullptr)
        : backend(backend), adapters(adapters) {}

    const Adaptation* matching(const float* weights) const {
        if (adapters) {
            for (const auto& adapter : *adapters) {
                if (adapter.selected == weights) {
                    return &adapter;
                }
            }
        }
        return nullptr;
    }

    LinearBackend* backend;
    const std::vector<Adaptation>* adapters;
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

Matrix validated_matrix(const Config& c, const AdapterConfig& a, const Layout& layout) {
    const Matrix selected = adapter_matrix(c, a, layout);
    if (a.rank < 1 || a.rank > 64 || a.rank > selected.input || a.rank > selected.output ||
        !(std::isfinite(a.alpha) && a.alpha > 0)) {
        throw std::invalid_argument("invalid LoRA rank or alpha");
    }
    return selected;
}

template <class Visit>
Index visit_adapters(const Config& model, const std::vector<AdapterConfig>& adapters, Visit visit) {
    Model::parameter_count(model);
    if (adapters.empty() || adapters.size() > 4 * model.layers + 1) {
        throw std::invalid_argument("invalid LoRA target count");
    }
    const Layout layout(model);
    Index offset = 0;
    std::vector<Index> selected;
    for (const auto& adapter : adapters) {
        const auto matrix = validated_matrix(model, adapter, layout);
        if (std::find(selected.begin(), selected.end(), matrix.offset) != selected.end()) {
            throw std::invalid_argument("duplicate LoRA target");
        }
        selected.push_back(matrix.offset);
        visit(adapter, matrix, offset);
        offset += adapter.rank * (matrix.input + matrix.output);
    }
    return offset;
}

std::vector<Adaptation> adapt_projections(const Config& model,
                                          const std::vector<AdapterConfig>& configs,
                                          const Buffer& base, const Buffer& weights,
                                          Buffer* gradient = nullptr) {
    std::vector<Adaptation> adapters;
    adapters.reserve(configs.size());
    visit_adapters(model, configs, [&](const auto& config, const auto& matrix, Index offset) {
        const Index a_size = matrix.input * config.rank;
        adapters.push_back({base.data() + matrix.offset, weights.data() + offset,
                            weights.data() + offset + a_size,
                            gradient ? gradient->data() + offset : nullptr,
                            gradient ? gradient->data() + offset + a_size : nullptr, config.rank,
                            config.alpha / static_cast<float>(config.rank)});
    });
    return adapters;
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
    if (const auto* a = projections.matching(w)) {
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
    if (const auto* a = projections.matching(w)) {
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

void rotate_qk(Buffer& qkv, const Config& c, Index rows, Index start = 0, bool inverse = false) {
    if (c.positions != PositionEncoding::Rotary) {
        return;
    }
    const Index channels = c.width / c.heads;
    for (Index i = 0; i < channels; i += 2) {
        const auto inverse_frequency = std::pow(10000.0, -static_cast<double>(i) / channels);
        for (Index r = 0; r < rows; ++r) {
            const auto theta = (start + r) * inverse_frequency;
            const float cosine = static_cast<float>(std::cos(theta));
            const float sine = static_cast<float>(std::sin(theta)) * (inverse ? -1.0F : 1.0F);
            for (Index h = 0; h < 2 * c.heads; ++h) {
                auto* pair = qkv.data() + r * 3 * c.width + h * channels + i;
                const float first = pair[0];
                const float second = pair[1];
                pair[0] = first * cosine - second * sine;
                pair[1] = first * sine + second * cosine;
            }
        }
    }
}

constexpr float gelu_scale = 0.79788456F;
constexpr float gelu_cubic = 0.044715F;

float gelu_tanh(float x) { return std::tanh(gelu_scale * x * (1.0F + gelu_cubic * x * x)); }

float gelu(float x) { return 0.5F * x * (1.0F + gelu_tanh(x)); }

float gelu_derivative(float x) {
    const float t = gelu_tanh(x);
    return 0.5F * (1.0F + t + x * (1.0F - t * t) * gelu_scale * (1.0F + 3 * gelu_cubic * x * x));
}

void attention_row(const float* query, const float* keys, const float* values, Index stride,
                   float* p, float* output, Index rows, Index channels) {
    const float scale = 1.0F / std::sqrt(static_cast<float>(channels));
    float peak = -std::numeric_limits<float>::infinity();
    for (Index s = 0; s < rows; ++s) {
        p[s] = dot(query, keys + s * stride, channels) * scale;
        peak = std::max(peak, p[s]);
    }
    float total = 0;
    for (Index s = 0; s < rows; ++s) {
        p[s] = std::exp(p[s] - peak);
        total += p[s];
    }
    for (Index s = 0; s < rows; ++s) {
        p[s] /= total;
        add_scaled(output, values + s * stride, p[s], channels);
    }
}

Buffer attend(const Buffer& qkv, Buffer& probabilities, Index rows, Index width, Index heads) {
    const Index channels = width / heads;
    probabilities.resize(heads * rows * rows);
    Buffer y(rows * width);
    for (Index h = 0; h < heads; ++h) {
        const Index offset = h * channels;
        for (Index r = 0; r < rows; ++r) {
            const auto* query = qkv.data() + r * 3 * width + offset;
            auto* p = probabilities.data() + (h * rows + r) * rows;
            attention_row(query, qkv.data() + width + offset, qkv.data() + 2 * width + offset,
                          3 * width, p, y.data() + r * width + offset, r + 1, channels);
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

void embed_token(float* dest, const Config& c, const Layout& layout, const float* weights,
                 std::uint16_t token, Index position) {
    std::copy_n(weights + layout.tokens + token * c.width, c.width, dest);
    if (c.positions == PositionEncoding::Absolute) {
        add_scaled(dest, weights + layout.positions + position * c.width, 1, c.width);
    }
}

Buffer finish_layer(const Config& c, const Layer& layer, const float* w, Index rows,
                    Projections backend, LayerCache& cache) {
    const Index d = c.width;
    cache.residual = linear(cache.attention, w + layer.project, rows, d, d, backend);
    add_scaled(cache.residual.data(), cache.input.data(), 1, cache.input.size());
    cache.norm2 = rms_norm(cache.residual, w + layer.norm2, rows, d);
    cache.expanded = linear(cache.norm2, w + layer.up, rows, d, c.hidden, backend);
    cache.activated.resize(cache.expanded.size());
    std::transform(cache.expanded.begin(), cache.expanded.end(), cache.activated.begin(), gelu);
    auto x = linear(cache.activated, w + layer.down, rows, c.hidden, d, backend);
    add_scaled(x.data(), cache.residual.data(), 1, x.size());
    return x;
}

Buffer run_layer(const Config& c, const Layer& layer, const float* w, Index rows,
                 Projections backend, LayerCache& cache) {
    const Index d = c.width;
    cache.norm1 = rms_norm(cache.input, w + layer.norm1, rows, d);
    cache.qkv = linear(cache.norm1, w + layer.qkv, rows, d, 3 * d, backend);
    rotate_qk(cache.qkv, c, rows);
    cache.attention = attend(cache.qkv, cache.probabilities, rows, d, c.heads);
    return finish_layer(c, layer, w, rows, backend, cache);
}

Tape run_forward(const Config& c, const Layout& layout, const Buffer& parameter, const Tokens& ids,
                 Index rows, Projections backend, TapeMode mode = TapeMode::Inference,
                 std::vector<Buffer>* kv = nullptr) {
    const Index d = c.width;
    const auto* w = parameter.data();
    Tape tape;
    Buffer x(rows * d);
    for (Index r = 0; r < rows; ++r) {
        embed_token(x.data() + r * d, c, layout, w, ids[r], r);
    }
    tape.recompute = mode == TapeMode::Recompute;
    if (mode != TapeMode::Inference) {
        tape.layers.resize(c.layers);
    }
    if (kv) {
        kv->resize(c.layers);
    }
    for (Index i = 0; i < layout.layers.size(); ++i) {
        LayerCache cache;
        cache.input = std::move(x);
        x = run_layer(c, layout.layers[i], w, rows, backend, cache);
        if (kv) {
            auto& target = (*kv)[i];
            target.resize(c.context * (2 * d));
            for (Index r = 0; r < rows; ++r) {
                std::copy_n(cache.qkv.data() + r * 3 * d + d, 2 * d, target.data() + r * 2 * d);
            }
        }
        if (mode == TapeMode::Store) {
            tape.layers[i] = std::move(cache);
        } else if (tape.recompute) {
            tape.layers[i].input = std::move(cache.input);
        }
    }
    tape.residual = std::move(x);
    tape.normalized = rms_norm(tape.residual, w + layout.norm, rows, d);
    tape.logits = linear(tape.normalized, w + layout.head, rows, d, c.vocab, backend);
    return tape;
}

float cross_entropy(Buffer& logits, const Tokens& ids, Index vocab, bool backward,
                    const Mask* mask = nullptr, Index supervised = 0) {
    const Index rows = ids.size() - 1;
    const Index samples = supervised == 0 ? rows : supervised;
    double loss = 0;
    const float scale = 1.0F / static_cast<float>(samples);
    for (Index r = 0; r < rows; ++r) {
        float* row = logits.data() + r * vocab;
        if (mask && !mask->empty() && (*mask)[r] == 0) {
            if (backward) {
                std::fill_n(row, vocab, 0.0F);
            }
            continue;
        }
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
    const float result = static_cast<float>(loss / static_cast<double>(samples));
    if (!std::isfinite(result)) {
        throw std::runtime_error("non-finite training loss");
    }
    return result;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void run_backward(const Config& c, const Layout& layout, const Buffer& parameter, const Tokens& ids,
                  Tape& tape, Buffer* gradient, Projections backend, TrainingMetrics& metrics) {
    const Index rows = ids.size() - 1;
    const Index d = c.width;
    const auto* w = parameter.data();
    const auto g = [&](Index offset) { return gradient ? gradient->data() + offset : nullptr; };
    const auto dnorm = linear_backward(tape.normalized, w + layout.head, tape.logits,
                                       g(layout.head), rows, d, c.vocab, backend);
    if (backend.adapters && backend.adapters->size() == 1 && backend.matching(w + layout.head)) {
        return;
    }
    auto dx = rms_backward(tape.residual, dnorm, w + layout.norm, g(layout.norm), rows, d);
    for (Index i = c.layers; i > 0; --i) {
        const auto& layer = layout.layers[i - 1];
        auto& cache = tape.layers[i - 1];
        if (tape.recompute) {
            const auto start = Clock::now();
            (void)run_layer(c, layer, w, rows, backend, cache);
            metrics.recompute_ms += elapsed_ms(start);
            ++metrics.recomputed_layers;
        }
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
        auto dqkv = attend_backward(cache, da, rows, d, c.heads);
        rotate_qk(dqkv, c, rows, 0, true);
        const auto dn1 = linear_backward(cache.norm1, w + layer.qkv, dqkv, g(layer.qkv), rows, d,
                                         3 * d, backend);
        dx = rms_backward(cache.input, dn1, w + layer.norm1, g(layer.norm1), rows, d);
        add_scaled(dx.data(), dr.data(), 1, dx.size());
        if (tape.recompute) {
            cache = {};
        }
    }
    if (gradient) {
        for (Index r = 0; r < rows; ++r) {
            add_scaled(g(layout.tokens + ids[r] * d), dx.data() + r * d, 1, d);
            if (c.positions == PositionEncoding::Absolute) {
                add_scaled(g(layout.positions + r * d), dx.data() + r * d, 1, d);
            }
        }
    }
}

void validate_tokens(const Config& config, const Tokens& tokens, Index min, Index max) {
    if (tokens.size() < min || tokens.size() > max ||
        std::any_of(tokens.begin(), tokens.end(), [&](auto id) { return id >= config.vocab; })) {
        throw std::invalid_argument("invalid token sequence length or vocabulary ID");
    }
}

Index supervised_count(const Tokens& tokens, const Mask* mask) {
    if (!mask || mask->empty()) {
        return tokens.size() - 1;
    }
    const Index supervised = std::count(mask->begin(), mask->end(), 1);
    if (mask->size() != tokens.size() - 1 || supervised == 0 ||
        std::any_of(mask->begin(), mask->end(), [](auto value) { return value > 1; })) {
        throw std::invalid_argument(
            "target mask must contain one binary entry per target and at least one active target");
    }
    return supervised;
}

void check_budget(const Config& config, Index budget, TrainingMemory memory) {
    if (Model::required_bytes(config, memory) > budget) {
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

constexpr Index max_generation_tokens = 4096;

void validate_generation(const Config& config, const Tokens& prompt,
                         const GenerationOptions& options) {
    validate_tokens(config, prompt, 1, max_generation_tokens);
    if (!(std::isfinite(options.temperature) && options.temperature >= 0.0F &&
          options.top_p > 0.0F && options.top_p <= 1.0F &&
          std::isfinite(options.repetition_penalty) && options.repetition_penalty >= 1.0F)) {
        throw std::invalid_argument("invalid generation settings");
    }
}

template <class Generator>
Tokens generate_tokens(const Generator& model, const Tokens& prompt, Index new_tokens,
                       const GenerationOptions& options) {
    if (prompt.size() > max_generation_tokens ||
        new_tokens > max_generation_tokens - prompt.size()) {
        throw std::invalid_argument("generation exceeds maximum output length");
    }
    GenerationSession session(model, prompt, options);
    for (Index i = 0; i < new_tokens; ++i) {
        session.next();
    }
    return session.tokens();
}

struct RateRange {
    Index begin;
    Index end;
    float multiplier;
};

std::vector<RateRange> rate_ranges(const Config& config, const Layout& layout,
                                   const ParameterGroups& groups) {
    std::vector<RateRange> result;
    Index start = 0;
    const auto append = [&](Index end, float multiplier) {
        if (multiplier > 0) {
            if (!result.empty() && result.back().end == start &&
                result.back().multiplier == multiplier) {
                result.back().end = end;
            } else {
                result.push_back({start, end, multiplier});
            }
        }
        start = end;
    };
    append(layout.positions, groups.embeddings);
    append(layout.layers.front().norm1,
           config.positions == PositionEncoding::Absolute ? groups.embeddings : 0.0F);
    for (Index i = 0; i < layout.layers.size(); ++i) {
        const auto& layer = layout.layers[i];
        const float factor = groups.layers.empty() ? 1 : groups.layers[i];
        const float norm_rate = factor * groups.normalization;
        if (!std::isfinite(norm_rate)) {
            throw std::invalid_argument("layer normalization rate multiplier overflow");
        }
        append(layer.qkv, norm_rate);
        append(layer.norm2, factor);
        append(layer.up, norm_rate);
        append(i + 1 == layout.layers.size() ? layout.norm : layout.layers[i + 1].norm1, factor);
    }
    append(layout.head, groups.normalization);
    append(layout.size, groups.output);
    if (result.empty()) {
        throw std::invalid_argument("at least one parameter group must be trainable");
    }
    return result;
}

void update(State& state, const Buffer& gradient, const Options& options,
            const std::vector<RateRange>& rates, TrainingMetrics& metrics) {
    if (state.step == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("training step counter exhausted");
    }
    double squared_norm = 0;
    for (const auto& rate : rates) {
        for (Index i = rate.begin; i < rate.end; ++i) {
            squared_norm += static_cast<double>(gradient[i]) * gradient[i];
        }
    }
    if (!std::isfinite(squared_norm)) {
        throw std::runtime_error("non-finite gradient");
    }
    const double norm = std::sqrt(squared_norm);
    const float clip = options.clip_norm > 0 && norm > options.clip_norm
                           ? static_cast<float>(options.clip_norm / norm)
                           : 1.0F;
    metrics.gradient_norm = norm;
    metrics.clipped = clip < 1;
    const auto next_step = state.step + 1;
    const bool adam = options.optimizer == Optimizer::Adam || options.optimizer == Optimizer::AdamW;
    const bool decoupled = options.optimizer == Optimizer::AdamW;
    const double correction1 = 1 - std::pow(options.beta1, static_cast<double>(next_step));
    const double correction2 = 1 - std::pow(options.beta2, static_cast<double>(next_step));
    const auto candidate = [&](Index i, double learning_rate) {
        const float weight = state.weights[i];
        const float g = clip * gradient[i] + (decoupled ? 0.0F : options.weight_decay * weight);
        float first = state.first[i];
        float second = state.second[i];
        double direction = g;
        if (adam) {
            first = options.beta1 * first + (1 - options.beta1) * g;
            second = options.beta2 * second + (1 - options.beta2) * g * g;
            const double moment = first / correction1;
            const double variance = second / correction2;
            direction = moment / (std::sqrt(variance) + options.epsilon);
        } else if (options.optimizer == Optimizer::Momentum) {
            first = options.beta1 * first + g;
            direction = first;
        }
        if (decoupled) {
            direction += options.weight_decay * weight;
        }
        return std::array<float, 3>{static_cast<float>(weight - learning_rate * direction), first,
                                    second};
    };
    // Validate the full update before touching the model. Recomputing each candidate avoids
    // retaining a second model-sized allocation for an update that could fail.
    for (const auto& rate : rates) {
        const double lr = static_cast<double>(options.learning_rate) * rate.multiplier;
        for (Index i = rate.begin; i < rate.end; ++i) {
            const auto next = candidate(i, lr);
            if (!std::all_of(next.begin(), next.end(), [](float x) { return std::isfinite(x); })) {
                throw std::runtime_error("non-finite optimizer update");
            }
        }
    }
    for (const auto& rate : rates) {
        const double lr = static_cast<double>(options.learning_rate) * rate.multiplier;
        for (Index i = rate.begin; i < rate.end; ++i) {
            const auto next = candidate(i, lr);
            state.weights[i] = next[0];
            state.first[i] = next[1];
            state.second[i] = next[2];
        }
    }
    state.step = next_step;
}

template <class Compute>
float train_sequences_impl(const Config& config, const Tokens* sequences, Index count,
                           const Mask* masks, State& state, Buffer& gradient, Buffer& scratch,
                           const Options& options, const std::vector<RateRange>& rates,
                           TrainingMetrics& metrics, Compute compute) {
    validate_options(options);
    if (count < 1 || count > 1024) {
        throw std::invalid_argument("batch must contain between 1 and 1024 sequences");
    }
    TrainingMetrics measured;
    measured.validation_ms = metrics.validation_ms;
    std::array<Index, 1024> targets{};
    for (Index i = 0; i < count; ++i) {
        validate_tokens(config, sequences[i], 2, config.context + 1);
        targets[i] = supervised_count(sequences[i], masks ? masks + i : nullptr);
        measured.supervised_tokens += targets[i];
    }
    gradient.assign(state.weights.size(), 0.0F);
    double loss = 0;
    for (Index i = 0; i < count; ++i) {
        Buffer& sequence_gradient = count == 1 ? gradient : scratch;
        if (count > 1) {
            scratch.assign(state.weights.size(), 0.0F);
        }
        loss += static_cast<double>(targets[i]) * compute(sequences[i], masks ? masks + i : nullptr,
                                                          targets[i], sequence_gradient, measured);
        if (count > 1) {
            const float fraction =
                static_cast<float>(targets[i]) / static_cast<float>(measured.supervised_tokens);
            add_scaled(gradient.data(), sequence_gradient.data(), fraction, gradient.size());
        }
    }
    const auto start = Clock::now();
    update(state, gradient, options, rates, measured);
    measured.optimizer_ms = elapsed_ms(start);
    metrics = measured;
    return static_cast<float>(loss / static_cast<double>(measured.supervised_tokens));
}

float step_gradients(const Config& config, const Layout& layout, const Buffer& weights,
                     const Tokens& tokens, const Mask* mask, Index supervised,
                     Buffer* base_gradient, Projections projections, TrainingMemory memory,
                     TrainingMetrics& metrics) {
    const auto forward = Clock::now();
    const auto mode = memory == TrainingMemory::Standard ? TapeMode::Store : TapeMode::Recompute;
    auto tape = run_forward(config, layout, weights, tokens, tokens.size() - 1, projections, mode);
    const auto loss = cross_entropy(tape.logits, tokens, config.vocab, true, mask, supervised);
    metrics.forward_ms += elapsed_ms(forward);
    const auto backward = Clock::now();
    run_backward(config, layout, weights, tokens, tape, base_gradient, projections, metrics);
    metrics.backward_ms += elapsed_ms(backward);
    return loss;
}

float validation_loss(const Config& config, const Layout& layout, const Buffer& weights,
                      const Tokens& tokens, const Mask* mask, Projections projections,
                      TrainingMetrics& metrics) {
    validate_tokens(config, tokens, 2, config.context + 1);
    const Index supervised = supervised_count(tokens, mask);
    const auto start = Clock::now();
    auto tape = run_forward(config, layout, weights, tokens, tokens.size() - 1, projections);
    const auto loss = cross_entropy(tape.logits, tokens, config.vocab, false, mask, supervised);
    metrics.validation_ms = elapsed_ms(start);
    return loss;
}

} // namespace

struct GenerationSession::Impl {
    Impl(Config config, const State& model, LinearBackend* backend, const Tokens& prompt,
         const GenerationOptions& options, const State* adapter = nullptr,
         std::vector<Adaptation> projections = {})
        : config(config), layout(config), model(&model), adapter(adapter),
          base_weights(model.weights.data()),
          adapter_weights(adapter ? adapter->weights.data() : nullptr), base_step(model.step),
          adapter_step(adapter ? adapter->step : 0), backend(backend),
          projections(std::move(projections)), options(options), rng(options.seed) {
        validate_generation(config, prompt, options);
        history.reserve(max_generation_tokens);
        history.assign(prompt.begin(), prompt.end());
    }

    Buffer prefill() {
        const auto rows = std::min(history.size(), static_cast<Index>(config.context));
        const Tokens window(history.end() - static_cast<Tokens::difference_type>(rows),
                            history.end());
        auto tape = run_forward(config, layout, model->weights, window, rows,
                                {backend, &projections}, TapeMode::Inference, &cache);
        check_logits(tape.logits);
        length = rows;
        return {tape.logits.end() - config.vocab, tape.logits.end()};
    }

    Buffer append() {
        const Index d = config.width;
        const Index channels = d / config.heads;
        const Projections dispatch(backend, &projections);
        Buffer x(d);
        Buffer scratch(length + 1);
        embed_token(x.data(), config, layout, base_weights, history.back(), length);
        for (Index i = 0; i < layout.layers.size(); ++i) {
            const auto& layer = layout.layers[i];
            LayerCache row;
            row.input = std::move(x);
            row.norm1 = rms_norm(row.input, base_weights + layer.norm1, 1, d);
            row.qkv = linear(row.norm1, base_weights + layer.qkv, 1, d, 3 * d, dispatch);
            rotate_qk(row.qkv, config, 1, length);
            auto* kv = cache[i].data();
            std::copy_n(row.qkv.data() + d, 2 * d, kv + length * 2 * d);
            row.attention.resize(d);
            for (Index h = 0; h < config.heads; ++h) {
                const Index offset = h * channels;
                attention_row(row.qkv.data() + offset, kv + offset, kv + d + offset, 2 * d,
                              scratch.data(), row.attention.data() + offset, length + 1, channels);
            }
            x = finish_layer(config, layer, base_weights, 1, dispatch, row);
        }
        const auto normalized = rms_norm(x, base_weights + layout.norm, 1, d);
        auto logits = linear(normalized, base_weights + layout.head, 1, d, config.vocab, dispatch);
        check_logits(logits);
        ++length;
        return logits;
    }

    std::uint16_t next() {
        if (history.size() == max_generation_tokens) {
            throw std::invalid_argument("generation exceeds maximum output length");
        }
        if (model->step != base_step || model->weights.data() != base_weights ||
            (adapter &&
             (adapter->step != adapter_step || adapter->weights.data() != adapter_weights))) {
            throw std::invalid_argument("model or adapter changed during generation");
        }
        // A sliding-window shift changes the attention history of retained tokens.
        // Rebuild after eviction to preserve the same logits as full-window inference.
        const auto logits = length == 0 || length == config.context ? prefill() : append();
        const auto token = select_token(logits.data(), config.vocab, history, options, rng);
        history.push_back(token);
        return token;
    }

    Config config;
    Layout layout;
    const State* model;
    const State* adapter;
    const float* base_weights;
    const float* adapter_weights;
    std::uint64_t base_step;
    std::uint64_t adapter_step;
    LinearBackend* backend;
    std::vector<Adaptation> projections;
    GenerationOptions options;
    std::mt19937 rng;
    Tokens history;
    std::vector<Buffer> cache;
    Index length = 0;
};

GenerationSession::GenerationSession(const Model& model, const Tokens& prompt,
                                     const GenerationOptions& options)
    : impl_(
          std::make_unique<Impl>(model.config(), model.state(), model.backend_, prompt, options)) {}

GenerationSession::GenerationSession(const Adapter& adapter, const Tokens& prompt,
                                     const GenerationOptions& options)
    : impl_(std::make_unique<Impl>(
          adapter.base_model().config(), adapter.base_model().state(),
          adapter.base_model().backend_, prompt, options, &adapter.state(),
          adapt_projections(adapter.base_model().config(), adapter.configs(),
                            adapter.base_model().state().weights, adapter.state().weights))) {}

GenerationSession::~GenerationSession() = default;
GenerationSession::GenerationSession(GenerationSession&&) noexcept = default;
GenerationSession& GenerationSession::operator=(GenerationSession&&) noexcept = default;

std::uint16_t GenerationSession::next() {
    if (!impl_) {
        throw std::logic_error("generation session has been moved");
    }
    return impl_->next();
}

const Tokens& GenerationSession::tokens() const noexcept {
    static const Tokens empty;
    return impl_ ? impl_->history : empty;
}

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
    if (c.positions != PositionEncoding::Absolute &&
        (c.positions != PositionEncoding::Rotary || (c.width / c.heads) % 2 != 0)) {
        throw std::invalid_argument("rotary position encoding requires an even head width");
    }
    const std::uint64_t d = c.width;
    const std::uint64_t n =
        d * (2ULL * c.vocab + c.context + 1 + c.layers * (4 * d + 2ULL * c.hidden + 2));
    if (n > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("parameter count or memory size is not addressable");
    }
    return static_cast<Index>(n);
}

std::size_t Model::required_bytes(const Config& c, TrainingMemory memory) {
    const std::uint64_t n = parameter_count(c);
    const std::uint64_t d = c.width;
    const std::uint64_t s = c.context;
    const std::uint64_t layer_cache = s * (10 * d + 2ULL * c.hidden + c.heads * s);
    // Standard keeps every layer cache. Recompute keeps one layer input per layer and
    // rebuilds a single full layer cache during backpropagation.
    const std::uint64_t tape_layers = memory == TrainingMemory::Standard
                                          ? c.layers * layer_cache
                                          : layer_cache + c.layers * s * d;
    // Include weights and moments, two reusable gradient buffers, the
    // forward tape, backward scratch, per-layer allocation overhead and space for
    // bounded generation tokens.
    const std::uint64_t floats =
        5 * n + tape_layers + s * (16 * d + 4ULL * c.hidden + c.vocab + 1) + c.vocab;
    const std::uint64_t sampler_bytes = c.vocab * (sizeof(std::uint32_t) + sizeof(double) + 1);
    const std::uint64_t bytes = floats * sizeof(float) + sampler_bytes + 32 * 1024 + 512 * c.layers;
    if (bytes > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("model memory size is not addressable");
    }
    return static_cast<Index>(bytes);
}

Model::Model(Config config, std::uint32_t seed, std::size_t budget, TrainingMemory memory)
    : config_(config), memory_(memory) {
    check_budget(config_, budget, memory_);
    const Layout layout(config_);
    state_ = {Buffer(layout.size), Buffer(layout.size), Buffer(layout.size), 0};
    initialize(state_.weights.data(), layout.size, config_.width, seed);
    for (const auto& layer : layout.layers) {
        std::fill_n(state_.weights.data() + layer.norm1, config_.width, 1.0F);
        std::fill_n(state_.weights.data() + layer.norm2, config_.width, 1.0F);
    }
    std::fill_n(state_.weights.data() + layout.norm, config_.width, 1.0F);
}

Model::Model(Config config, State state, std::size_t budget, TrainingMemory memory)
    : config_(config), memory_(memory) {
    check_budget(config_, budget, memory_);
    restore(std::move(state));
}

void Model::restore(State state) {
    validate_state(state, parameter_count(config_));
    state_ = std::move(state);
}

void Model::set_parameter_groups(ParameterGroups groups) {
    const auto valid = [](float rate) { return std::isfinite(rate) && rate >= 0; };
    if (!valid(groups.embeddings) || !valid(groups.normalization) || !valid(groups.output) ||
        (!groups.layers.empty() && groups.layers.size() != config_.layers) ||
        !std::all_of(groups.layers.begin(), groups.layers.end(), valid)) {
        throw std::invalid_argument("invalid parameter group learning rate multipliers");
    }
    (void)rate_ranges(config_, Layout(config_), groups);
    groups_ = std::move(groups);
}

float Model::train(const Tokens& tokens, const Options& options) {
    return train_sequences(&tokens, 1, nullptr, options);
}

float Model::train(const Tokens& tokens, const Mask& mask, const Options& options) {
    return train_sequences(&tokens, 1, &mask, options);
}

float Model::train_batch(const std::vector<Tokens>& sequences, const Options& options) {
    return train_sequences(sequences.data(), sequences.size(), nullptr, options);
}

float Model::train_batch(const std::vector<Tokens>& sequences, const std::vector<Mask>& masks,
                         const Options& options) {
    if (!masks.empty() && sequences.size() != masks.size()) {
        throw std::invalid_argument("batch target mask count differs from sequence count");
    }
    return train_sequences(sequences.data(), sequences.size(),
                           masks.empty() ? nullptr : masks.data(), options);
}

float Model::train_sequences(const Tokens* sequences, Index count, const Mask* masks,
                             const Options& options) {
    const Layout layout(config_);
    const auto rates = rate_ranges(config_, layout, groups_);
    return train_sequences_impl(config_, sequences, count, masks, state_, gradient_,
                                sequence_gradient_, options, rates, metrics_,
                                [&](const Tokens& tokens, const Mask* mask, Index supervised,
                                    Buffer& grad, TrainingMetrics& metrics) {
                                    return step_gradients(config_, layout, state_.weights, tokens,
                                                          mask, supervised, &grad, backend_,
                                                          memory_, metrics);
                                });
}

float Model::loss(const Tokens& tokens) const { return loss(tokens, {}); }

float Model::loss(const Tokens& tokens, const Mask& mask) const {
    return validation_loss(config_, Layout(config_), state_.weights, tokens, &mask, backend_,
                           metrics_);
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
    return generate_tokens(*this, prompt, new_tokens, options);
}

std::size_t Adapter::parameter_count(const Config& model, const AdapterConfig& adapter) {
    return parameter_count(model, std::vector<AdapterConfig>{adapter});
}

std::size_t Adapter::required_bytes(const Config& model, const AdapterConfig& adapter) {
    return required_bytes(model, std::vector<AdapterConfig>{adapter});
}

std::size_t Adapter::parameter_count(const Config& model,
                                     const std::vector<AdapterConfig>& adapters) {
    return visit_adapters(model, adapters, [](const auto&, const auto&, Index) {});
}

std::size_t Adapter::required_bytes(const Config& model,
                                    const std::vector<AdapterConfig>& adapters) {
    std::uint64_t extra_scratch = 0;
    const std::uint64_t trainable =
        visit_adapters(model, adapters, [&](const auto& a, const auto& m, Index) {
            extra_scratch = std::max<std::uint64_t>(
                extra_scratch, model.context * (m.input + m.output + 2 * a.rank));
        });
    const std::uint64_t bytes = Model::required_bytes(model) +
                                (5 * trainable + extra_scratch) * sizeof(float) +
                                128 * adapters.size();
    if (bytes > std::numeric_limits<Index>::max()) {
        throw std::invalid_argument("LoRA memory size is not addressable");
    }
    return static_cast<Index>(bytes);
}

Adapter::Adapter(const Model& base, AdapterConfig config, std::uint32_t seed, std::size_t budget)
    : Adapter(base, std::vector<AdapterConfig>{config}, nullptr, seed, budget) {}

Adapter::Adapter(const Model& base, AdapterConfig config, State state, std::size_t budget)
    : Adapter(base, std::vector<AdapterConfig>{config}, &state, 0, budget) {}

Adapter::Adapter(const Model& base, std::vector<AdapterConfig> configs, State* state,
                 std::uint32_t seed, std::size_t budget)
    : base_(&base), configs_(std::move(configs)) {
    if (required_bytes(base.config(), configs_) > budget) {
        throw std::invalid_argument("LoRA model and training buffers exceed the memory budget");
    }
    if (state) {
        restore(std::move(*state));
        return;
    }
    const auto size = parameter_count(base.config(), configs_);
    state_ = {Buffer(size), Buffer(size), Buffer(size), 0};
    visit_adapters(base.config(), configs_, [&](const auto& a, const auto& m, Index offset) {
        initialize(state_.weights.data() + offset, m.input * a.rank, m.input, seed);
        ++seed;
    });
}

Adapter Adapter::multi(const Model& base, std::vector<AdapterConfig> configs, std::uint32_t seed,
                       std::size_t budget) {
    return Adapter(base, std::move(configs), nullptr, seed, budget);
}

Adapter Adapter::multi(const Model& base, std::vector<AdapterConfig> configs, State state,
                       std::size_t budget) {
    return Adapter(base, std::move(configs), &state, 0, budget);
}

Model Adapter::merged(std::size_t budget) const {
    const auto& config = base_->config();
    check_budget(config, budget, TrainingMemory::Standard);
    const auto& w = base_->state().weights;
    State combined{w, Buffer(w.size()), Buffer(w.size()), 0};
    visit_adapters(config, configs_,
                   [&](const AdapterConfig& target, const Matrix& matrix, Index offset) {
                       const auto* a = state_.weights.data() + offset;
                       const auto* b = a + matrix.input * target.rank;
                       const float scale = target.alpha / static_cast<float>(target.rank);
                       for (Index i = 0; i < matrix.input; ++i) {
                           auto* row = combined.weights.data() + matrix.offset + i * matrix.output;
                           for (Index r = 0; r < target.rank; ++r) {
                               add_scaled(row, b + r * matrix.output,
                                          scale * a[i * target.rank + r], matrix.output);
                           }
                       }
                   });
    return Model(config, std::move(combined), budget);
}

void Adapter::restore(State state) {
    validate_state(state, parameter_count(base_->config(), configs_));
    state_ = std::move(state);
}

float Adapter::train(const Tokens& tokens, const Options& options) {
    return train_sequences(&tokens, 1, nullptr, options);
}

float Adapter::train(const Tokens& tokens, const Mask& mask, const Options& options) {
    return train_sequences(&tokens, 1, &mask, options);
}

float Adapter::train_batch(const std::vector<Tokens>& sequences, const Options& options) {
    return train_sequences(sequences.data(), sequences.size(), nullptr, options);
}

float Adapter::train_batch(const std::vector<Tokens>& sequences, const std::vector<Mask>& masks,
                           const Options& options) {
    if (!masks.empty() && sequences.size() != masks.size()) {
        throw std::invalid_argument("batch target mask count differs from sequence count");
    }
    return train_sequences(sequences.data(), sequences.size(),
                           masks.empty() ? nullptr : masks.data(), options);
}

float Adapter::train_sequences(const Tokens* sequences, Index count, const Mask* masks,
                               const Options& options) {
    const auto& c = base_->config();
    const Layout layout(c);
    const auto& w = base_->state().weights;
    return train_sequences_impl(
        c, sequences, count, masks, state_, gradient_, sequence_gradient_, options,
        {{0, state_.weights.size(), 1}}, metrics_,
        [&](const Tokens& tokens, const Mask* mask, Index supervised, Buffer& grad,
            TrainingMetrics& metrics) {
            const auto projections = adapt_projections(c, configs_, w, state_.weights, &grad);
            return step_gradients(c, layout, w, tokens, mask, supervised, nullptr,
                                  {base_->backend_, &projections}, base_->training_memory(),
                                  metrics);
        });
}

float Adapter::loss(const Tokens& tokens) const { return loss(tokens, {}); }

float Adapter::loss(const Tokens& tokens, const Mask& mask) const {
    const auto& config = base_->config();
    const auto& w = base_->state().weights;
    const auto adapters = adapt_projections(config, configs_, w, state_.weights);
    return validation_loss(config, Layout(config), w, tokens, &mask, {base_->backend_, &adapters},
                           metrics_);
}

std::vector<float> Adapter::logits(const Tokens& tokens) const {
    const auto& c = base_->config();
    validate_tokens(c, tokens, 1, c.context);
    const Layout layout(c);
    const auto& w = base_->state().weights;
    const auto adapters = adapt_projections(c, configs_, w, state_.weights);
    auto tape = run_forward(c, layout, w, tokens, tokens.size(), {base_->backend_, &adapters});
    check_logits(tape.logits);
    return std::move(tape.logits);
}

Tokens Adapter::generate(const Tokens& prompt, Index new_tokens,
                         const GenerationOptions& options) const {
    return generate_tokens(*this, prompt, new_tokens, options);
}

} // namespace st
