#include "st/train.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class F> void rejects(F operation, const char* message) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void gradient_check() {
    const st::Config config{5, 3, 4, 2, 6, 2};
    const std::vector<uint16_t> tokens{0, 1, 2, 4};
    st::Model model(config, 27);
    const st::State original = model.state();
    st::Options options;
    options.optimizer = st::Optimizer::Sgd;
    options.learning_rate = 0.1F;
    options.weight_decay = 0.0F;
    options.clip_norm = 0.0F;
    const auto baseline = model.loss(tokens);
    const auto training_loss = model.train(tokens, options);
    check(std::abs(baseline - training_loss) < 1E-6F,
          "training must return pre-update cross entropy");
    const st::State updated = model.state();
    check(updated.step == 1, "optimizer step was not advanced");

    constexpr float epsilon = 0.001F;
    std::size_t active = 0;
    for (std::size_t i = 0; i < original.weights.size(); ++i) {
        st::State perturbed = original;
        perturbed.weights[i] += epsilon;
        model.restore(perturbed);
        const float high = model.loss(tokens);
        perturbed.weights[i] -= 2 * epsilon;
        model.restore(std::move(perturbed));
        const float low = model.loss(tokens);
        const float exact = (original.weights[i] - updated.weights[i]) / options.learning_rate;
        const float estimate = (high - low) / (2 * epsilon);
        check(std::abs(exact - estimate) < 0.0025F + 0.015F * std::abs(exact),
              "transformer gradient disagrees with central difference");
        active += std::abs(exact) > 0.001F;
    }
    check(active > original.weights.size() / 2, "too few parameters received gradients");
}

void loss_reference_and_causality() {
    st::Model model({4, 3, 4, 2, 5, 1}, 3);
    auto zeroed = model.state();
    std::fill(zeroed.weights.begin(), zeroed.weights.end(), 0.0F);
    model.restore(zeroed);
    check(std::abs(model.loss({0, 1, 2, 3}) - std::log(4.0F)) < 1E-6F,
          "uniform logits must produce log(vocabulary size) loss");
    st::Model causal({4, 3, 4, 2, 5, 1}, 3);
    const auto prefix = causal.logits({0, 1});
    const auto extended = causal.logits({0, 1, 2});
    check(std::equal(prefix.begin(), prefix.end(), extended.begin()),
          "future tokens affected logits for an earlier position");
}

void learns_and_resumes() {
    const st::Config config{6, 6, 12, 3, 24, 1};
    const std::vector<uint16_t> train{1, 2, 3, 1, 2, 3, 1};
    const std::vector<uint16_t> validation{1, 2, 3, 1};
    st::Model model(config, 5);
    st::Model resumed(config, 99);
    st::Options options;
    options.learning_rate = 0.01F;
    const auto before = model.loss(validation);
    for (int i = 0; i < 70; ++i) {
        check(std::isfinite(model.train(train, options)), "training loss became non-finite");
        if (i == 34) {
            resumed.restore(model.state());
        } else if (i > 34) {
            resumed.train(train, options);
        }
    }

    const float after = model.loss(validation);
    std::cout << "Validation cross entropy " << before << " -> " << after << '\n';
    check(after < before / 8, "training did not improve the controlled validation sequence");
    check(model.state().weights == resumed.state().weights, "resumed weights diverged");
    check(model.state().first == resumed.state().first, "resumed first moment diverged");
    check(model.state().second == resumed.state().second, "resumed second moment diverged");
    check(model.generate({1}, 5) == std::vector<uint16_t>({1, 2, 3, 1, 2, 3}),
          "trained model did not generate the learned continuation");
}

class ProbeBackend final : public st::LinearBackend {
  public:
    bool fallback = false;
    unsigned forwards = 0;
    unsigned backwards = 0;

    bool forward(const float* x, const float* w, float* y, std::size_t rows, std::size_t input,
                 std::size_t output) override {
        ++forwards;
        y[0] = 123;
        if (fallback) {
            return false;
        }
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t o = 0; o < output; ++o) {
                y[r * output + o] = 0;
                for (std::size_t i = 0; i < input; ++i) {
                    y[r * output + o] += x[r * input + i] * w[i * output + o];
                }
            }
        }
        return true;
    }

    bool backward(const float* x, const float* w, const float* dy, float* dx, float* dw,
                  std::size_t rows, std::size_t input, std::size_t output) override {
        ++backwards;
        dx[0] = dw[0] = 123;
        if (fallback) {
            return false;
        }
        std::fill_n(dx, rows * input, 0.0F);
        std::fill_n(dw, input * output, 0.0F);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t i = 0; i < input; ++i) {
                for (std::size_t o = 0; o < output; ++o) {
                    dx[r * input + i] += dy[r * output + o] * w[i * output + o];
                    dw[i * output + o] += x[r * input + i] * dy[r * output + o];
                }
            }
        }
        return true;
    }
};

void backend_dispatch() {
    const st::Config config{6, 3, 5, 1, 7, 1};
    const std::vector<uint16_t> tokens{1, 2, 3, 1};
    st::Model cpu(config, 19);
    st::Model accelerated(config, 19);
    ProbeBackend probe;
    accelerated.set_linear_backend(&probe);
    st::Options options;
    options.optimizer = st::Optimizer::Sgd;
    for (bool fallback : {false, true}) {
        probe.fallback = fallback;
        const float expected = cpu.train(tokens, options);
        const float observed = accelerated.train(tokens, options);
        check(std::abs(expected - observed) < 1E-5F, "backend loss disagreed with CPU");
        for (std::size_t i = 0; i < cpu.state().weights.size(); ++i) {
            check(std::abs(cpu.state().weights[i] - accelerated.state().weights[i]) < 1E-5F,
                  "backend weight updates disagreed with CPU");
        }
    }
    check(probe.forwards > 4 && probe.backwards > 4, "training did not call the backend");
}

void optimizer_arithmetic() {
    const st::Config config{5, 3, 6, 2, 8, 1};
    const std::vector<uint16_t> tokens{0, 1, 2, 3};
    st::Model baseline(config, 51);
    const auto original = baseline.state();
    st::Options options;
    options.learning_rate = 0.1F;
    options.clip_norm = 0.0F;
    options.optimizer = st::Optimizer::Sgd;
    baseline.train(tokens, options);
    for (const auto optimizer :
         {st::Optimizer::Sgd, st::Optimizer::Momentum, st::Optimizer::Adam, st::Optimizer::AdamW}) {
        st::Model model(config, original);
        options.optimizer = optimizer;
        options.weight_decay = 0.2F;
        const auto initial = original.weights;
        model.train(tokens, options);
        for (std::size_t i = 0; i < initial.size(); ++i) {
            const float gradient =
                (initial[i] - baseline.state().weights[i]) / options.learning_rate;
            const float decay = options.weight_decay * initial[i];
            const float g = optimizer == st::Optimizer::AdamW ? gradient : gradient + decay;
            float direction = g;
            if (optimizer == st::Optimizer::Adam || optimizer == st::Optimizer::AdamW) {
                if (std::abs(g) < 0.001F) {
                    continue;
                }
                direction = g / (std::abs(g) + options.epsilon);
                check(std::abs(model.state().first[i] - (1 - options.beta1) * g) < 1E-6F,
                      "Adam first moment differs from the reference");
                check(std::abs(model.state().second[i] - (1 - options.beta2) * g * g) < 1E-6F,
                      "Adam second moment differs from the reference");
            }
            if (optimizer == st::Optimizer::AdamW) {
                direction += decay;
            }
            if (optimizer == st::Optimizer::Momentum) {
                check(std::abs(model.state().first[i] - direction) < 1E-6F,
                      "SGD momentum differs from the reference");
            }
            const float expected = initial[i] - options.learning_rate * direction;
            check(std::abs(model.state().weights[i] - expected) < 1E-5F,
                  "optimizer update differs from the reference");
        }
    }
}

void micro_batch() {
    const st::Config config{5, 3, 4, 2, 6, 1};
    const std::vector<uint16_t> long_sequence{0, 1, 2, 3};
    const std::vector<uint16_t> short_sequence{3, 1};
    st::Model model(config, 7);
    st::Model long_model(config, model.state());
    st::Model short_model(config, model.state());
    st::Options options;
    options.learning_rate = 0.1F;
    options.clip_norm = 0.0F;
    options.optimizer = st::Optimizer::Sgd;
    const float long_loss = long_model.train(long_sequence, options);
    const float short_loss = short_model.train(short_sequence, options);
    const float loss = model.train_batch({long_sequence, short_sequence}, options);
    check(std::abs(loss - (0.75F * long_loss + 0.25F * short_loss)) < 1E-6F,
          "batch loss was not weighted by token count");
    check(model.state().step == 1, "batch must perform exactly one optimizer step");
    for (std::size_t i = 0; i < model.state().weights.size(); ++i) {
        const float expected =
            0.75F * long_model.state().weights[i] + 0.25F * short_model.state().weights[i];
        check(std::abs(model.state().weights[i] - expected) < 1E-6F,
              "batch gradient was not weighted by token count");
    }
    const auto before = model.state();
    rejects([&] { model.train_batch({long_sequence, {0, 7}}, options); },
            "batch accepted an invalid sequence");
    check(model.state().step == before.step && model.state().weights == before.weights,
          "failed batch mutated trainer state");
}

void adapter_training() {
    const st::Config config{6, 6, 12, 3, 24, 1};
    st::Model base(config, 7);
    const auto frozen = base.state();
    const std::vector<uint16_t> tokens{1, 2, 3, 1, 2, 3, 1};
    const std::vector<uint16_t> validation{1, 2, 3, 1};
    const float baseline = base.loss(validation);
    st::Adapter adapter(base, {4, 8, st::AdapterTarget::Output, 0}, 19);
    check(std::abs(adapter.loss(validation) - baseline) < 1E-6F,
          "untrained LoRA changes the base output");
    const auto original = adapter.state();
    st::Options options;
    options.learning_rate = 0.02F;
    for (int i = 0; i < 80; ++i) {
        adapter.train(tokens, options);
    }
    const float adapted = adapter.loss(validation);
    std::cout << "LoRA validation cross entropy " << baseline << " -> " << adapted << '\n';
    check(adapted < baseline / 8, "LoRA did not improve validation predictions");
    check(base.state().weights == frozen.weights && base.state().first == frozen.first &&
              base.state().second == frozen.second && base.state().step == frozen.step,
          "LoRA changed frozen base state");
    check(adapter.state().weights != original.weights && adapter.state().step == 80,
          "LoRA did not update adapter state");
    check(adapter.generate({1}, 5) == std::vector<uint16_t>({1, 2, 3, 1, 2, 3}),
          "trained LoRA did not generate the learned continuation");
}

void adapter_gradients() {
    st::Model base({5, 3, 4, 2, 6, 2}, 27);
    const std::vector<uint16_t> tokens{0, 1, 2, 4};
    st::Options options;
    options.optimizer = st::Optimizer::Sgd;
    options.learning_rate = 0.1F;
    options.clip_norm = 0.0F;
    for (const auto target : {st::AdapterTarget::Qkv, st::AdapterTarget::AttentionOutput,
                              st::AdapterTarget::FeedForwardUp, st::AdapterTarget::FeedForwardDown,
                              st::AdapterTarget::Output}) {
        st::Adapter adapter(base, {2, 4, target, target == st::AdapterTarget::Output ? 0U : 1U},
                            12);
        adapter.train(tokens, options);
        const auto original = adapter.state();
        adapter.train(tokens, options);
        const auto updated = adapter.state();
        for (std::size_t i = 0; i < original.weights.size(); ++i) {
            constexpr float epsilon = 0.001F;
            auto perturbed = original;
            perturbed.weights[i] += epsilon;
            adapter.restore(perturbed);
            const float high = adapter.loss(tokens);
            perturbed.weights[i] -= 2 * epsilon;
            adapter.restore(std::move(perturbed));
            const float low = adapter.loss(tokens);
            const float exact = (original.weights[i] - updated.weights[i]) / options.learning_rate;
            const float estimate = (high - low) / (2 * epsilon);
            check(std::abs(exact - estimate) < 0.0025F + 0.015F * std::abs(exact),
                  "LoRA gradient disagrees with central difference");
        }
    }
}

void schedule_values() {
    st::LearningRateSchedule schedule;
    schedule.warmup_steps = 2;
    schedule.total_steps = 6;
    schedule.final_fraction = 0.2F;
    schedule.decay = st::LearningRateDecay::Cosine;
    const auto lr = [&](std::uint64_t step) {
        return st::scheduled_learning_rate(0.1F, step, schedule);
    };
    check(std::abs(lr(0) - 0.05F) < 1E-6F, "incorrect learning rate at warmup start");
    check(std::abs(lr(1) - 0.1F) < 1E-6F, "incorrect learning rate at warmup end");
    check(std::abs(lr(2) - 0.1F) < 1E-6F, "incorrect learning rate at decay start");
    check(std::abs(lr(3) - 0.08F) < 1E-6F, "incorrect cosine-decayed learning rate");
    check(std::abs(lr(5) - 0.02F) < 1E-6F, "incorrect final learning rate");
    check(lr(6) == lr(5), "schedule did not clamp after the training horizon");
    schedule.total_steps = 2;
    rejects([&] { (void)lr(0); }, "invalid cosine horizon accepted");
}

void sampling_bounds() {
    st::Model model({4, 3, 4, 2, 6, 1}, 3);
    const auto saved = model.state();
    auto zeroed = saved;
    std::fill(zeroed.weights.begin(), zeroed.weights.end(), 0.0F);
    model.restore(std::move(zeroed));
    st::GenerationOptions options;
    options.temperature = 0.75F;
    options.top_k = 1;
    check(model.generate({3}, 4, options) == std::vector<uint16_t>({3, 0, 0, 0, 0}),
          "top-k sampling did not honor its size limit");
    options.top_k = 0;
    options.top_p = 0.1F;
    check(model.generate({3}, 4, options) == std::vector<uint16_t>({3, 0, 0, 0, 0}),
          "nucleus sampling did not select the minimal probability prefix");
    options.top_p = 1.0F;
    options.top_k = 2;
    options.seed = 13;
    const auto sampled = model.generate({3}, 20, options);
    check(sampled == model.generate({3}, 20, options), "seeded token sampling differs");
    check(std::all_of(sampled.begin() + 1, sampled.end(), [](auto id) { return id < 2; }),
          "sampled token was outside top-k");
    check(std::count(sampled.begin(), sampled.end(), 1) > 0,
          "sampling never left the greedy token");
    model.restore(saved);
    const std::vector<uint16_t> prompt{3, 1, 1};
    auto logits = model.logits(prompt);
    const auto row = logits.end() - model.config().vocab;
    options.temperature = 0;
    options.repetition_penalty = 2.0F;
    for (const auto id : {1, 3}) {
        row[id] *= row[id] < 0 ? 2.0F : 0.5F;
    }
    check(model.generate(prompt, 1, options).back() == std::max_element(row, logits.end()) - row,
          "repetition penalty disagreed with the reference");
}

void safety_checks() {
    const st::Config config{8, 4, 8, 2, 16, 1};
    const auto bytes = st::Model::required_bytes(config);
    rejects([&] { st::Model invalid(config, 1, bytes - 1); }, "budget was not enforced");
    rejects([] { st::Model invalid({8, 4, 8, 3, 16, 1}); }, "invalid head count accepted");

    st::Model model(config, 1, bytes);
    rejects([&] { model.train({1}); }, "incomplete sequence accepted");
    rejects([&] { model.train({1, 8}); }, "out of range token accepted");
    rejects([&] { model.generate({}, 1); }, "empty prompt accepted");
    auto corrupted = model.state();
    corrupted.second[0] = -1;
    rejects([&] { model.restore(corrupted); }, "invalid optimizer state accepted");
    corrupted.second[0] = 0;
    corrupted.weights[0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { model.restore(corrupted); }, "non-finite checkpoint accepted");
    check(model.state().step == 0, "failed operations advanced the optimizer");
}

} // namespace

int main() {
    try {
        gradient_check();
        loss_reference_and_causality();
        learns_and_resumes();
        backend_dispatch();
        optimizer_arithmetic();
        micro_batch();
        adapter_training();
        adapter_gradients();
        schedule_values();
        sampling_bounds();
        safety_checks();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
