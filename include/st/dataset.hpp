#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace st {

enum class DatasetFormat { Text, JsonlText, JsonlPromptResponse, JsonlChat };

struct DatasetOptions {
    std::size_t context = 16;
    std::uint32_t shuffle_seed = 0;
    DatasetFormat format = DatasetFormat::Text;
    std::string text_field = "text";
    std::string cache_path;
    bool deduplicate = true;
};

struct DatasetIssue {
    std::size_t line = 0;
    std::string message;
};

struct DatasetStats {
    std::uint64_t file_bytes = 0;
    std::uint64_t text_bytes = 0;
    std::uint64_t codepoints = 0;
    std::uint64_t unusual_characters = 0;
    std::uint64_t duplicates = 0;
    std::uint64_t rejected_lines = 0;
    std::string preview;
    std::vector<DatasetIssue> issues;
    bool cache_hit = false;
};

struct DatasetSequence {
    std::vector<std::uint16_t> tokens;
    // When present, element i selects whether tokens[i + 1] contributes to loss.
    std::vector<std::uint8_t> target_mask;
};

class Dataset {
  public:
    static Dataset from_text(std::string train, std::string validation,
                             std::uint32_t shuffle_seed = 0);
    static Dataset open(const std::string& train_path, const std::string& validation_path = {},
                        const DatasetOptions& options = {});

    std::uint64_t id() const { return id_; }
    std::size_t train_bytes() const { return train_.bytes; }
    std::size_t validation_bytes() const { return validation_.bytes; }
    const DatasetStats& stats() const { return stats_; }
    bool streams_text() const { return !train_.path.empty(); }

    DatasetSequence training_window(std::size_t position, std::size_t context,
                                    std::uint64_t epoch) const;
    std::size_t next_position(std::size_t position, std::size_t context) const;
    std::vector<DatasetSequence> validation_windows(std::size_t context,
                                                    std::size_t max_windows = 8) const;

  private:
    struct Source {
        std::string text;
        std::string mask;
        std::string path;
        std::size_t offset = 0;
        std::size_t bytes = 0;
    };

    DatasetSequence read_window(const Source& source, std::size_t position,
                                std::size_t context) const;
    void set_identity();

    Source train_;
    Source validation_;
    DatasetStats stats_;
    std::uint64_t id_ = 0;
    std::uint32_t seed_ = 0;
};

} // namespace st
