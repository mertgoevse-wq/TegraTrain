#pragma once

#include "st/train.hpp"

#include <optional>
#include <string>

namespace st {

struct CheckpointCursor {
    uint64_t epoch = 0;
    uint64_t position = 0;
    uint64_t dataset_id = 0;
    uint32_t random_state = 1;
    std::optional<float> validation_loss;
};

struct LoadedCheckpoint {
    Model model;
    Options options;
    CheckpointCursor cursor;
    bool recovered = false;
};

struct LoadedAdapter {
    Adapter adapter;
    Options options;
    CheckpointCursor cursor;
    bool recovered = false;
};

void save_checkpoint(const std::string& path, const Model& model, const Options& options,
                     const CheckpointCursor& cursor = {});
LoadedCheckpoint load_checkpoint(const std::string& path, size_t budget = Model::default_budget);

void save_adapter(const std::string& path, const Adapter& adapter, const Options& options,
                  const CheckpointCursor& cursor = {});
// The base model must remain alive and unchanged while the returned adapter is in use.
LoadedAdapter load_adapter(const std::string& path, const Model& base,
                           size_t budget = Model::default_budget);
LoadedAdapter load_adapter(const std::string& path, const Model&& base,
                           size_t budget = Model::default_budget) = delete;

} // namespace st
