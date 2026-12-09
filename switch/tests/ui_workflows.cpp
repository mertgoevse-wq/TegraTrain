#include "canvas.hpp"
#include "workflow.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>

int main() {
    using namespace studio;

    const auto settings = read_preferences("STNX-UI-1 1 0 1 0.8 32 0.95 1.15 4242 128");
    assert(settings && settings->german && !settings->touch && settings->show_validation);
    assert(settings->sampling.temperature == 0.8F && settings->sampling.top_k == 32);
    assert(settings->sampling.seed == 4242 && settings->max_tokens == 128);
    assert(read_preferences(write_preferences(*settings))->sampling.top_p == 0.95F);
    assert(!read_preferences("STNX-UI-1 1 1 1 0.8 32 0.95 1.15 1 0"));
    assert(!read_preferences("STNX-UI-1 7 0 1 0.8 32 0.95 1.15 1 128"));
    assert(!read_preferences("STNX-UI-1 0 1 1 0.8 32 0.95 1.15 1 128 extra"));

    RunPlan plan;
    assert(read_goal("2 300", plan) && plan.goal == Goal::Tokens && plan.target == 300);
    assert(!read_goal("4 300", plan));
    assert(goal_progress(plan, 1, 0, 100) == 1.0 / 3);
    assert(goal_progress(plan, 2, 0, 400) == 1.0);
    assert(!goal_reached(plan, 2, 0, 299));
    assert(goal_reached(plan, 2, 0, 300));
    assert(read_goal("1 10", plan) && goal_reached(plan, 1, 10, 0));
    assert(read_goal("0 15", plan) && goal_reached(plan, 15, 0, 0));
    assert(!read_goal("0 -1", plan));

    st::Options optimizer;
    assert(read_expert("2 0.01 0.2 0.04 4 2 50 0.1 3 0.01", optimizer, plan));
    assert(optimizer.optimizer == st::Optimizer::Adam && plan.batch == 4);
    assert(plan.schedule.decay == st::LearningRateDecay::Cosine && plan.patience == 3);
    assert(!read_expert("2 0.01 0.2 0.04 0 2 50 0.1 3 0.01", optimizer, plan));
    assert(!read_expert("2 0.01 0.2 0.04 4 51 50 0.1 3 0.01", optimizer, plan));
    assert(plan.batch == 4);

    ValidationTracker tracker;
    assert(!tracker.observe(2.0F, 0.1F));
    assert(!tracker.observe(1.95F, 0.1F));
    assert(tracker.stale == 1);
    assert(tracker.observe(1.8F, 0.1F));
    assert(tracker.stale == 0);
    assert(!tracker.observe(1.75F, 0.1F));
    assert(tracker.stale == 1);

    const RunState state{plan, 42, tracker};
    const auto metadata = write_run(state, 555, 11);
    const auto loaded = read_run(metadata, 555, 11);
    assert(loaded && loaded->tokens == 42 && loaded->plan.schedule.warmup_steps == 2);
    assert(loaded->validation.stale == 1 && loaded->validation.best == 1.8F);
    assert(!read_run(metadata, 555, 12));
    assert(!read_run(metadata, 552, 11));
    assert(safe_project_name("exp_42"));
    assert(!safe_project_name("../demo"));
    assert(!safe_project_name(""));

    std::string_view umlauts = u8"äöüÄÖÜß";
    assert(take_glyph(umlauts) == U'ä');
    assert(take_glyph(umlauts) == U'ö');
    assert(take_glyph(umlauts) == U'ü');
    assert(take_glyph(umlauts) == U'Ä');
    assert(take_glyph(umlauts) == U'Ö');
    assert(take_glyph(umlauts) == U'Ü');
    assert(take_glyph(umlauts) == U'ß');
    assert(umlauts.empty());
    std::string_view truncated = "\xe2\x82";
    assert(take_glyph(truncated) == U'?' && truncated.empty());
    assert(glyph(U'ä') != glyph(U'?'));
    assert(glyph(U'ß') != glyph(U'?'));
}
