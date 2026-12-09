#pragma once

#include "st/train.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace studio {

enum class Goal { Steps, Epochs, Tokens };

struct Preferences {
    bool german = false;
    bool touch = true;
    bool show_validation = true;
    st::GenerationOptions sampling;
    unsigned max_tokens = 64;
};

struct RunPlan {
    Goal goal = Goal::Steps;
    std::uint64_t target = 0;
    unsigned batch = 1;
    unsigned patience = 0;
    float min_delta = 0.001F;
    st::LearningRateSchedule schedule;
};

struct ValidationTracker {
    std::optional<float> best;
    unsigned stale = 0;

    bool observe(float loss, float min_delta) {
        if (!best) {
            best = loss;
            return false;
        }
        if (loss < *best && *best - loss >= min_delta) {
            best = loss;
            stale = 0;
            return true;
        }
        if (stale != std::numeric_limits<unsigned>::max()) {
            ++stale;
        }
        return false;
    }
};

struct RunState {
    RunPlan plan;
    std::uint64_t tokens = 0;
    ValidationTracker validation;
};

inline std::istringstream fields(std::string_view text) {
    std::istringstream input{std::string(text)};
    input.imbue(std::locale::classic());
    return input;
}

inline std::ostringstream output_fields() {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<float>::max_digits10);
    return output;
}

inline bool at_end(std::istream& input) { return (input >> std::ws).eof(); }

inline bool valid_sampling(const Preferences& settings) {
    const auto& options = settings.sampling;
    return options.temperature >= 0 && options.temperature <= 8 && options.top_k <= 256 &&
           options.top_p > 0 && options.top_p <= 1 && options.repetition_penalty > 0 &&
           options.repetition_penalty <= 4 && settings.max_tokens >= 1 && settings.max_tokens <= 256;
}

inline bool read_sampling(std::string_view text, Preferences& settings) {
    auto input = fields(text);
    auto candidate = settings;
    auto& sampling = candidate.sampling;
    if (!(input >> sampling.temperature >> sampling.top_k >> sampling.top_p >>
          sampling.repetition_penalty >> sampling.seed >> candidate.max_tokens) ||
        !at_end(input) || !valid_sampling(candidate)) {
        return false;
    }
    settings = candidate;
    return true;
}

inline std::string write_sampling(const Preferences& settings) {
    auto output = output_fields();
    const auto& options = settings.sampling;
    output << options.temperature << ' ' << options.top_k << ' ' << options.top_p << ' '
           << options.repetition_penalty << ' ' << options.seed << ' ' << settings.max_tokens;
    return output.str();
}

inline std::optional<Preferences> read_preferences(std::string_view input) {
    auto stream = fields(input);
    std::string magic;
    Preferences settings;
    if (!(stream >> magic >> settings.german >> settings.touch >> settings.show_validation) ||
        magic != "STNX-UI-1") {
        return std::nullopt;
    }
    std::string sampling;
    std::getline(stream, sampling);
    return read_sampling(sampling, settings) && at_end(stream) ? std::optional(settings) : std::nullopt;
}

inline std::string write_preferences(const Preferences& settings) {
    auto output = output_fields();
    output << "STNX-UI-1 " << settings.german << ' ' << settings.touch << ' '
           << settings.show_validation << ' ' << write_sampling(settings);
    return output.str();
}

inline bool read_goal(std::string_view text, RunPlan& plan) {
    auto input = fields(text);
    unsigned kind;
    std::uint64_t target;
    if (!(input >> kind >> target) || !at_end(input) || kind > 2 || target > 1000000000000ULL) {
        return false;
    }
    plan.goal = static_cast<Goal>(kind);
    plan.target = target;
    return true;
}

inline std::uint64_t goal_counter(Goal goal, std::uint64_t steps, std::uint64_t epochs,
                                  std::uint64_t tokens) {
    switch (goal) {
    case Goal::Steps:
        return steps;
    case Goal::Epochs:
        return epochs;
    case Goal::Tokens:
        return tokens;
    }
    return 0;
}

inline double goal_progress(const RunPlan& plan, std::uint64_t steps, std::uint64_t epochs,
                            std::uint64_t tokens) {
    if (plan.target == 0) {
        return 0;
    }
    return static_cast<double>(std::min(goal_counter(plan.goal, steps, epochs, tokens), plan.target)) /
           static_cast<double>(plan.target);
}

inline bool goal_reached(const RunPlan& plan, std::uint64_t steps, std::uint64_t epochs,
                         std::uint64_t tokens) {
    return plan.target != 0 && goal_counter(plan.goal, steps, epochs, tokens) >= plan.target;
}

inline bool valid_plan(const RunPlan& plan) {
    return plan.batch >= 1 && plan.batch <= 8 && plan.schedule.warmup_steps <= 1000000000ULL &&
           plan.schedule.total_steps <= 1000000000ULL &&
           (plan.schedule.total_steps == 0 ||
            (plan.schedule.warmup_steps < plan.schedule.total_steps &&
             plan.schedule.total_steps - plan.schedule.warmup_steps >= 2)) &&
           plan.schedule.final_fraction > 0 && plan.schedule.final_fraction <= 1 &&
           plan.patience <= 10000 && plan.min_delta >= 0 && plan.min_delta <= 100;
}

inline bool read_expert(std::string_view text, st::Options& options, RunPlan& plan) {
    auto input = fields(text);
    auto candidate = options;
    auto proposed = plan;
    unsigned optimizer;
    auto& schedule = proposed.schedule;
    if (!(input >> optimizer >> candidate.learning_rate >> candidate.clip_norm >> candidate.weight_decay >>
          proposed.batch >> schedule.warmup_steps >> schedule.total_steps >> schedule.final_fraction >>
          proposed.patience >> proposed.min_delta) ||
        !at_end(input) || optimizer > 3 || !valid_plan(proposed)) {
        return false;
    }
    candidate.optimizer = static_cast<st::Optimizer>(optimizer);
    try {
        st::validate_options(candidate);
    } catch (const std::invalid_argument&) {
        return false;
    }
    schedule.decay = schedule.total_steps == 0 ? st::LearningRateDecay::Constant : st::LearningRateDecay::Cosine;
    options = candidate;
    plan = proposed;
    return true;
}

inline std::string write_expert(const st::Options& options, const RunPlan& plan) {
    auto output = output_fields();
    output << static_cast<unsigned>(options.optimizer) << ' ' << options.learning_rate << ' '
           << options.clip_norm << ' ' << options.weight_decay << ' ' << plan.batch << ' '
           << plan.schedule.warmup_steps << ' ' << plan.schedule.total_steps << ' '
           << plan.schedule.final_fraction << ' ' << plan.patience << ' ' << plan.min_delta;
    return output.str();
}

inline std::string write_run(const RunState& state, std::uint64_t dataset, std::uint64_t step) {
    auto output = output_fields();
    const auto& plan = state.plan;
    const auto& schedule = plan.schedule;
    output << "STNX-RUN-1 " << dataset << ' ' << step << ' ' << state.tokens << ' '
           << static_cast<unsigned>(plan.goal) << ' ' << plan.target << ' ' << plan.batch << ' '
           << plan.patience << ' ' << plan.min_delta << ' ' << schedule.warmup_steps << ' '
           << schedule.total_steps << ' ' << schedule.final_fraction << ' '
           << state.validation.best.value_or(-1) << ' ' << state.validation.stale;
    return output.str();
}

inline std::optional<RunState> read_run(std::string_view text, std::uint64_t dataset,
                                        std::uint64_t step) {
    auto input = fields(text);
    std::string magic;
    std::uint64_t stored_dataset, stored_step;
    unsigned goal;
    float best;
    RunState state;
    auto& plan = state.plan;
    auto& schedule = plan.schedule;
    if (!(input >> magic >> stored_dataset >> stored_step >> state.tokens >> goal >> plan.target >>
          plan.batch >> plan.patience >> plan.min_delta >> schedule.warmup_steps >>
          schedule.total_steps >> schedule.final_fraction >> best >> state.validation.stale) ||
        !at_end(input) || magic != "STNX-RUN-1" || stored_dataset != dataset || stored_step != step ||
        goal > 2 || !valid_plan(plan) || !std::isfinite(best) || (best != -1 && best < 0)) {
        return std::nullopt;
    }
    plan.goal = static_cast<Goal>(goal);
    schedule.decay = schedule.total_steps == 0 ? st::LearningRateDecay::Constant : st::LearningRateDecay::Cosine;
    if (best >= 0) {
        state.validation.best = best;
    }
    return state;
}

inline bool safe_project_name(std::string_view name) {
    return !name.empty() && name.size() <= 32 && std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-';
    });
}

} // namespace studio
