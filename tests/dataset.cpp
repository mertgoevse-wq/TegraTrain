#include "st/dataset.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

namespace fs = std::filesystem;

struct Workspace {
    fs::path path = fs::temp_directory_path() /
                    ("switchtrain-dataset-" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    Workspace() { fs::create_directory(path); }
    ~Workspace() {
        std::error_code error;
        fs::remove_all(path, error);
    }

    std::string write(const std::string& name, const std::string& contents) const {
        const auto target = path / name;
        std::ofstream output(target, std::ios::binary);
        output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        if (!output) {
            throw std::runtime_error("Unable to write test corpus");
        }
        return target.u8string();
    }
};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_text(const Workspace& workspace) {
    const std::string train = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n\xC3\xA4\x01\n";
    const std::string validation = "abcdefghijklmnopqrstuvwxyz9876543210";
    const auto train_path = workspace.write("train.txt", train);
    const auto validation_path = workspace.write("heldout.txt", validation);
    st::DatasetOptions options;
    options.context = 4;
    const auto dataset = st::Dataset::open(train_path, validation_path, options);
    const auto demo = st::Dataset::from_text(train, validation);
    require(dataset.id() == demo.id(), "Streaming and in-memory identity differ");
    require(dataset.streams_text(), "TXT file must be streamed");
    require(dataset.train_bytes() == train.size() &&
                dataset.validation_bytes() == validation.size(),
            "Explicit training and validation sizes changed");
    const auto& stats = dataset.stats();
    require(stats.file_bytes == train.size() + validation.size() && stats.unusual_characters == 1 &&
                stats.codepoints + 1 == stats.text_bytes && stats.preview.find("ABCD") == 0,
            "TXT statistics are wrong");
    const auto first = dataset.training_window(0, 4, 0);
    require(first.tokens == std::vector<std::uint16_t>({'A', 'B', 'C', 'D', 'E'}) &&
                first.target_mask.empty() && dataset.next_position(0, 4) == 4,
            "Streaming window differs from the original bytes");
    const auto windows = dataset.validation_windows(4, 3);
    require(windows.size() == 3 && windows.front().tokens != windows.back().tokens,
            "Validation did not sample distinct positions");
    require(windows[1].tokens == dataset.validation_windows(4, 3)[1].tokens,
            "Validation windows are nondeterministic");

    options.shuffle_seed = 19;
    const auto shuffled = st::Dataset::open(train_path, validation_path, options);
    const auto reloaded = st::Dataset::open(train_path, validation_path, options);
    require(shuffled.id() != dataset.id() && shuffled.training_window(4, 4, 2).tokens ==
                                                 reloaded.training_window(4, 4, 2).tokens,
            "Seeded ordering is not deterministic");
    bool different = false;
    for (std::size_t p = 0;;) {
        different |=
            shuffled.training_window(p, 4, 0).tokens != shuffled.training_window(p, 4, 1).tokens;
        p = shuffled.next_position(p, 4);
        if (p == 0) {
            break;
        }
    }
    require(different, "Shuffle schedule never changed across epochs");
    const auto unicode_split =
        workspace.write("split.txt", std::string(45, 'a') + "\xc3\xa4" + std::string(5, 'b'));
    options.shuffle_seed = 0;
    const auto split = st::Dataset::open(unicode_split, {}, options);
    require(split.train_bytes() == 45 && split.validation_bytes() == 7,
            "Automatic split cut a UTF-8 character");
    try {
        st::Dataset::open(workspace.write("bad.txt", "abcdefghij\xc0\xa2"
                                                     "abcdefghij"),
                          {}, options);
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Streaming parser accepted invalid UTF-8");
}

void test_jsonl(const Workspace& workspace) {
    auto options = st::DatasetOptions{};
    options.context = 4;
    options.format = st::DatasetFormat::JsonlText;
    options.text_field = "body";
    options.cache_path = (workspace.path / "corpus.stnd").u8string();
    const std::string first = "{\"body\":\"Some text \\u00e4 \\uD83C\\uDF1F\"}\n";
    const std::string rest = "{broken\n{\"other\":\"missing field\"}\n"
                             "{\"body\":\"Separate validation sample.\"}\n";
    auto path = workspace.write("corpus.jsonl", first + first + rest);
    const auto parsed = st::Dataset::open(path, {}, options);
    require(parsed.stats().duplicates == 1 && parsed.stats().rejected_lines == 2 &&
                parsed.stats().issues.size() == 2 && parsed.stats().issues[0].line == 3,
            "JSONL line issues or deduplication are wrong");
    require(parsed.stats().preview.find("Some text") == 0 &&
                fs::exists(fs::u8path(options.cache_path)),
            "JSONL preview or token cache is missing");
    const auto cached = st::Dataset::open(path, {}, options);
    require(cached.stats().cache_hit && cached.id() == parsed.id() &&
                cached.stats().preview == parsed.stats().preview,
            "Cache reload lost dataset metadata");
    path = workspace.write("corpus.jsonl", "{\"body\":\"Changed training example.\"}\n" + rest);
    const auto changed = st::Dataset::open(path, {}, options);
    require(!changed.stats().cache_hit && changed.id() != parsed.id(),
            "Source change did not invalidate cache");
    workspace.write("corpus.stnd", "STNXTOKNbad cache");
    const auto recovered = st::Dataset::open(path, {}, options);
    require(!recovered.stats().cache_hit && recovered.id() == changed.id() &&
                st::Dataset::open(path, {}, options).stats().cache_hit,
            "Corrupt cache was not safely rebuilt");
}

void test_structured(const Workspace& workspace) {
    auto options = st::DatasetOptions{};
    options.context = 4;
    options.format = st::DatasetFormat::JsonlPromptResponse;
    const auto pair =
        workspace.write("pairs.jsonl", "{\"prompt\":\"P1\",\"response\":\"AAAAAA\"}\n"
                                       "{\"prompt\":\"P2\",\"response\":\"BBBBBB\"}\n");
    const auto dataset = st::Dataset::open(pair, {}, options);
    require(dataset.stats().preview.find("user: P1\nassistant: AAAAAA") == 0,
            "Prompt/response import did not show role delimiters");
    const auto sequence = dataset.training_window(0, 4, 0);
    require(sequence.target_mask.size() == 4, "Expected supervised target masks");
    bool supervised = false;
    for (std::size_t i = 0; i < sequence.target_mask.size(); ++i) {
        if (sequence.target_mask[i] != 0) {
            require(sequence.tokens[i + 1] == 'A', "Prompt or role delimiter was supervised");
            supervised = true;
        }
    }
    require(supervised, "No response targets were supervised");

    options.format = st::DatasetFormat::JsonlChat;
    const auto chat =
        workspace.write("chat.jsonl", "{\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},"
                                      "{\"role\":\"assistant\",\"content\":\"Answer one\"}]}\n"
                                      "{\"messages\":[{\"role\":\"system\",\"content\":\"Guide\"},"
                                      "{\"role\":\"assistant\",\"content\":\"Answer two\"}]}\n");
    const auto dialogue = st::Dataset::open(chat, {}, options);
    require(dialogue.stats().preview.find("user: Q\nassistant: Answer one") == 0 &&
                !dialogue.validation_windows(4).empty(),
            "Chat import lost roles or validation targets");
}

} // namespace

int main() {
    try {
        Workspace workspace;
        test_text(workspace);
        test_jsonl(workspace);
        test_structured(workspace);
        std::cout
            << "Dataset streaming, previews, JSONL, masks, shuffling and cache tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
