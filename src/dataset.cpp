#include "st/dataset.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

#ifdef _WIN32
#include <filesystem>
#endif

namespace st {
namespace {

constexpr std::size_t preview_limit = 320;
constexpr std::size_t jsonl_limit = 1024 * 1024;
constexpr std::size_t line_limit = 64 * 1024;
constexpr std::size_t issue_limit = 12;
constexpr std::uint64_t hash_offset = 14695981039346656037ull;
constexpr std::uint64_t hash_prime = 1099511628211ull;
constexpr std::string_view cache_magic = "STNXTOKN\1";

auto file_path(const std::string& path) {
#ifdef _WIN32
    return std::filesystem::u8path(path);
#else
    return path;
#endif
}

void add_hash(std::uint64_t& hash, std::string_view bytes) {
    for (const unsigned char byte : bytes) {
        hash = (hash ^ byte) * hash_prime;
    }
}

void add_hash(std::uint64_t& hash, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        hash = (hash ^ ((value >> shift) & 0xff)) * hash_prime;
    }
}

std::ifstream open_file(const std::string& path) {
    std::ifstream file(file_path(path), std::ios::binary);
    if (!file) {
        throw std::runtime_error("Unable to open dataset file");
    }
    return file;
}

std::size_t file_size(std::ifstream& file) {
    file.seekg(0, std::ios::end);
    const auto size = file.tellg();
    file.seekg(0);
    if (!file || size < 0 ||
        static_cast<std::uint64_t>(size) > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("Unable to determine dataset file size");
    }
    return static_cast<std::size_t>(size);
}

template <typename Read>
void scan_file(std::ifstream& file, std::size_t offset, std::size_t size, Read consume) {
    file.clear();
    file.seekg(static_cast<std::streamoff>(offset));
    std::array<char, 8192> buffer{};
    while (size != 0) {
        const auto count = std::min(buffer.size(), size);
        if (!file.read(buffer.data(), static_cast<std::streamsize>(count))) {
            throw std::runtime_error("Dataset changed or could not be read");
        }
        consume(std::string_view(buffer.data(), count));
        size -= count;
    }
}

bool continuation(unsigned char byte) { return (byte & 0xc0) == 0x80; }

class Utf8Stats {
  public:
    explicit Utf8Stats(DatasetStats& stats) : stats_(stats) {}

    void add(std::string_view text) {
        for (const unsigned char byte : text) {
            if (remaining_ == 0) {
                character_size_ = 0;
                if (byte < 0x80) {
                    point_ = byte;
                } else if (byte >= 0xc2 && byte <= 0xdf) {
                    set(byte & 0x1f, 1, 0x80);
                } else if (byte >= 0xe0 && byte <= 0xef) {
                    set(byte & 0x0f, 2, 0x800);
                } else if (byte >= 0xf0 && byte <= 0xf4) {
                    set(byte & 0x07, 3, 0x10000);
                } else {
                    invalid();
                }
            } else {
                if (!continuation(byte)) {
                    invalid();
                }
                point_ = (point_ << 6) | (byte & 0x3f);
                if (--remaining_ == 0 && (point_ < minimum_ || point_ > 0x10ffff ||
                                          (point_ >= 0xd800 && point_ <= 0xdfff))) {
                    invalid();
                }
            }
            character_[character_size_++] = static_cast<char>(byte);
            if (remaining_ == 0) {
                ++stats_.codepoints;
                if (point_ == 0) {
                    invalid();
                }
                const bool unusual = (point_ < 32 && point_ != 9 && point_ != 10 && point_ != 13) ||
                                     (point_ >= 0x7f && point_ <= 0x9f) ||
                                     (point_ >= 0x200b && point_ <= 0x200f) ||
                                     (point_ >= 0x202a && point_ <= 0x202e) ||
                                     (point_ >= 0x2066 && point_ <= 0x2069) || point_ == 0xfffd;
                stats_.unusual_characters += unusual;
                if (preview_open_) {
                    if (stats_.preview.size() + character_size_ <= preview_limit) {
                        if (unusual) {
                            stats_.preview += '?';
                        } else {
                            stats_.preview.append(character_.data(), character_size_);
                        }
                    } else {
                        preview_open_ = false;
                    }
                }
            }
        }
        stats_.text_bytes += text.size();
    }

    void finish() const {
        if (remaining_ != 0) {
            invalid();
        }
    }

  private:
    [[noreturn]] static void invalid() {
        throw std::runtime_error("Dataset must be valid UTF-8 without NUL");
    }
    void set(unsigned point, unsigned remaining, unsigned minimum) {
        point_ = point;
        remaining_ = remaining;
        minimum_ = minimum;
    }

    DatasetStats& stats_;
    std::array<char, 4> character_{};
    std::size_t character_size_ = 0;
    unsigned point_ = 0;
    unsigned remaining_ = 0;
    unsigned minimum_ = 0;
    bool preview_open_ = true;
};

struct Json {
    enum class Type { Other, String, Array, Object };
    Type type = Type::Other;
    std::string text;
    std::vector<Json> children;
    std::vector<std::string> keys;

    const Json& field(std::string_view key) const {
        const auto found = std::find(keys.rbegin(), keys.rend(), key);
        if (type != Type::Object || found == keys.rend()) {
            throw std::runtime_error("Missing field " + std::string(key));
        }
        return children[static_cast<std::size_t>(keys.rend() - found - 1)];
    }

    const std::string& string() const {
        if (type != Type::String) {
            throw std::runtime_error("Expected a text string");
        }
        return text;
    }
};

class JsonParser {
  public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    Json parse() {
        auto result = value(0);
        whitespace();
        if (!input_.empty()) {
            invalid();
        }
        return result;
    }

  private:
    [[noreturn]] static void invalid() { throw std::runtime_error("Invalid JSON"); }
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    char peek() const { return input_.empty() ? '\0' : input_.front(); }

    void whitespace() {
        while (peek() == ' ' || peek() == '\t' || peek() == '\r' || peek() == '\n') {
            input_.remove_prefix(1);
        }
    }

    bool accept(char expected) {
        if (peek() != expected) {
            return false;
        }
        input_.remove_prefix(1);
        return true;
    }

    void expect(char expected) {
        if (!accept(expected)) {
            invalid();
        }
    }

    unsigned hex() {
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = peek();
            if (digit(c)) {
                value = value * 16 + static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value = value * 16 + static_cast<unsigned>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value = value * 16 + static_cast<unsigned>(c - 'A' + 10);
            } else {
                invalid();
            }
            input_.remove_prefix(1);
        }
        return value;
    }

    unsigned unicode() {
        unsigned high = hex();
        if (high >= 0xd800 && high <= 0xdbff) {
            expect('\\');
            expect('u');
            const unsigned low = hex();
            if (low < 0xdc00 || low > 0xdfff) {
                invalid();
            }
            high = 0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00);
        } else if (high >= 0xdc00 && high <= 0xdfff) {
            invalid();
        }
        return high;
    }

    static void append_utf8(std::string& text, unsigned point) {
        if (point <= 0x7f) {
            text += static_cast<char>(point);
        } else if (point <= 0x7ff) {
            text += static_cast<char>(0xc0 | (point >> 6));
            text += static_cast<char>(0x80 | (point & 0x3f));
        } else if (point <= 0xffff) {
            text += static_cast<char>(0xe0 | (point >> 12));
            text += static_cast<char>(0x80 | ((point >> 6) & 0x3f));
            text += static_cast<char>(0x80 | (point & 0x3f));
        } else {
            text += static_cast<char>(0xf0 | (point >> 18));
            text += static_cast<char>(0x80 | ((point >> 12) & 0x3f));
            text += static_cast<char>(0x80 | ((point >> 6) & 0x3f));
            text += static_cast<char>(0x80 | (point & 0x3f));
        }
    }

    std::string string() {
        expect('"');
        std::string result;
        while (!accept('"')) {
            const char byte = peek();
            if (static_cast<unsigned char>(byte) < 0x20) {
                invalid();
            }
            input_.remove_prefix(1);
            if (byte != '\\') {
                result += byte;
                continue;
            }
            const auto code = peek();
            if (code == '\0') {
                invalid();
            }
            input_.remove_prefix(1);
            switch (code) {
            case '"':
            case '\\':
            case '/':
                result += code;
                break;
            case 'b':
                result += '\b';
                break;
            case 'f':
                result += '\f';
                break;
            case 'n':
                result += '\n';
                break;
            case 'r':
                result += '\r';
                break;
            case 't':
                result += '\t';
                break;
            case 'u':
                append_utf8(result, unicode());
                break;
            default:
                invalid();
            }
        }
        return result;
    }

    void scalar() {
        for (const std::string_view literal : {"true", "false", "null"}) {
            if (input_.substr(0, literal.size()) == literal) {
                input_.remove_prefix(literal.size());
                return;
            }
        }
        auto digits = [this] {
            if (!digit(peek())) {
                invalid();
            }
            while (digit(peek())) {
                input_.remove_prefix(1);
            }
        };
        accept('-');
        if (!accept('0')) {
            digits();
        }
        if (accept('.')) {
            digits();
        }
        if (accept('e') || accept('E')) {
            if (!accept('+')) {
                accept('-');
            }
            digits();
        }
    }

    Json value(unsigned depth) {
        if (depth > 32) {
            throw std::runtime_error("JSON nesting exceeds 32 levels");
        }
        whitespace();
        Json parsed;
        if (peek() == '"') {
            parsed.type = Json::Type::String;
            parsed.text = string();
            return parsed;
        }
        const bool object = accept('{');
        if (!object && !accept('[')) {
            scalar();
            return parsed;
        }
        parsed.type = object ? Json::Type::Object : Json::Type::Array;
        const char end = object ? '}' : ']';
        whitespace();
        if (!accept(end)) {
            do {
                whitespace();
                if (object) {
                    parsed.keys.push_back(string());
                    whitespace();
                    expect(':');
                }
                parsed.children.push_back(value(depth + 1));
                whitespace();
            } while (accept(','));
            expect(end);
        }
        return parsed;
    }

    std::string_view input_;
};

struct Record {
    std::string text;
    std::string mask;
};

void append_message(Record& record, const std::string& role, const std::string& content) {
    if (role != "user" && role != "assistant" && role != "system") {
        throw std::runtime_error("Chat role must be user, assistant, or system");
    }
    record.text += role + ": " + content + '\n';
    record.mask.append(role.size() + 2, '\0');
    record.mask.append(content.size(), role == "assistant" ? '\1' : '\0');
    record.mask += '\0';
}

Record parse_record(std::string_view line, const DatasetOptions& options) {
    DatasetStats raw_stats;
    Utf8Stats raw_validator(raw_stats);
    raw_validator.add(line);
    raw_validator.finish();
    const auto json = JsonParser(line).parse();
    Record record;
    if (options.format == DatasetFormat::JsonlText) {
        record.text = json.field(options.text_field).string();
        if (record.text.empty()) {
            throw std::runtime_error("Selected text field is empty");
        }
        record.text += '\n';
    } else if (options.format == DatasetFormat::JsonlPromptResponse) {
        append_message(record, "user", json.field("prompt").string());
        append_message(record, "assistant", json.field("response").string());
    } else {
        const auto& messages = json.field("messages");
        if (messages.type != Json::Type::Array || messages.children.empty()) {
            throw std::runtime_error("Expected a non-empty messages array");
        }
        for (const auto& message : messages.children) {
            append_message(record, message.field("role").string(),
                           message.field("content").string());
        }
    }
    if (!record.mask.empty() && record.mask.find('\1') == std::string::npos) {
        throw std::runtime_error("No assistant response text");
    }
    DatasetStats text_stats;
    Utf8Stats text_validator(text_stats);
    text_validator.add(record.text);
    text_validator.finish();
    return record;
}

std::vector<Record> parse_jsonl(const std::string& path, const DatasetOptions& options,
                                DatasetStats& stats, std::unordered_set<std::string>& seen) {
    auto file = open_file(path);
    std::vector<Record> records;
    std::string line;
    for (std::size_t number = 1; std::getline(file, line); ++number) {
        if (line.find_first_not_of(" \r\t") == std::string::npos) {
            continue;
        }
        try {
            if (line.size() > line_limit) {
                throw std::runtime_error("JSONL line exceeds 64 KiB");
            }
            if (number == 1 && line.compare(0, 3, "\xef\xbb\xbf") == 0) {
                line.erase(0, 3);
            }
            auto record = parse_record(line, options);
            if (options.deduplicate && !seen.insert(record.text).second) {
                ++stats.duplicates;
            } else {
                records.push_back(std::move(record));
            }
        } catch (const std::runtime_error& error) {
            ++stats.rejected_lines;
            if (stats.issues.size() < issue_limit) {
                stats.issues.push_back({number, error.what()});
            }
        }
    }
    if (file.bad()) {
        throw std::runtime_error("Unable to read JSONL dataset");
    }
    return records;
}

Record combine_records(const std::vector<Record>& records, std::size_t begin, std::size_t end) {
    Record combined;
    for (auto index = begin; index < end; ++index) {
        combined.text += records[index].text;
        combined.mask += records[index].mask;
    }
    return combined;
}

void put_number(std::string& output, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        output += static_cast<char>(value >> shift);
    }
}

void put_blob(std::string& output, std::string_view text) {
    put_number(output, text.size());
    output.append(text);
}

std::uint64_t take_number(std::string_view& input) {
    if (input.size() < 8) {
        throw std::runtime_error("Truncated token cache");
    }
    std::uint64_t value = 0;
    for (unsigned index = 0; index < 8; ++index) {
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(input[index]))
                 << (8 * index);
    }
    input.remove_prefix(8);
    return value;
}

std::string take_blob(std::string_view& input) {
    const auto size = take_number(input);
    if (size > input.size()) {
        throw std::runtime_error("Truncated token cache text");
    }
    const auto count = static_cast<std::size_t>(size);
    std::string text(input.substr(0, count));
    input.remove_prefix(count);
    return text;
}

void put_record(std::string& output, const Record& record) {
    put_blob(output, record.text);
    std::string mask((record.mask.size() + 7) / 8, '\0');
    for (std::size_t index = 0; index < record.mask.size(); ++index) {
        if (record.mask[index] != 0) {
            mask[index / 8] = static_cast<char>(static_cast<unsigned char>(mask[index / 8]) |
                                                (1u << (index % 8)));
        }
    }
    put_blob(output, mask);
}

Record take_record(std::string_view& input) {
    Record result{take_blob(input), {}};
    const auto packed = take_blob(input);
    if (!packed.empty()) {
        if (packed.size() != (result.text.size() + 7) / 8) {
            throw std::runtime_error("Invalid token cache supervision mask");
        }
        result.mask.resize(result.text.size());
        for (std::size_t index = 0; index < result.mask.size(); ++index) {
            result.mask[index] = static_cast<char>(
                (static_cast<unsigned char>(packed[index / 8]) >> (index % 8)) & 1);
        }
    }
    return result;
}

bool restore_cache(const std::string& path, std::uint64_t key, DatasetStats& stats, Record& train,
                   Record& validation) {
    try {
        auto file = open_file(path);
        const auto count = file_size(file);
        if (count < cache_magic.size() + 16 || count > 4 * jsonl_limit) {
            return false;
        }
        std::string blob(count, '\0');
        if (!file.read(blob.data(), static_cast<std::streamsize>(count))) {
            return false;
        }
        std::string_view input(blob.data(), blob.size() - 8);
        std::string_view footer(blob.data() + blob.size() - 8, 8);
        auto checksum = hash_offset;
        add_hash(checksum, input);
        if (take_number(footer) != checksum || input.substr(0, cache_magic.size()) != cache_magic) {
            return false;
        }
        input.remove_prefix(cache_magic.size());
        if (take_number(input) != key) {
            return false;
        }
        auto restored = stats;
        restored.duplicates = take_number(input);
        restored.rejected_lines = take_number(input);
        const auto issue_count = take_number(input);
        if (issue_count > issue_limit) {
            return false;
        }
        for (std::uint64_t index = 0; index < issue_count; ++index) {
            const auto line = static_cast<std::size_t>(take_number(input));
            restored.issues.push_back({line, take_blob(input)});
        }
        auto first = take_record(input);
        auto second = take_record(input);
        if (!input.empty()) {
            return false;
        }
        restored.cache_hit = true;
        stats = std::move(restored);
        train = std::move(first);
        validation = std::move(second);
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}

void save_cache(const std::string& path, std::uint64_t key, const DatasetStats& stats,
                const Record& train, const Record& validation) {
    std::string content(cache_magic);
    put_number(content, key);
    put_number(content, stats.duplicates);
    put_number(content, stats.rejected_lines);
    put_number(content, stats.issues.size());
    for (const auto& issue : stats.issues) {
        put_number(content, issue.line);
        put_blob(content, issue.message);
    }
    put_record(content, train);
    put_record(content, validation);
    auto checksum = hash_offset;
    add_hash(checksum, content);
    put_number(content, checksum);
    std::ofstream file(file_path(path), std::ios::binary | std::ios::trunc);
    file.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::size_t window_count(std::size_t bytes, std::size_t context) {
    if (context == 0 || bytes <= context) {
        throw std::invalid_argument("Dataset split is shorter than one context window");
    }
    return (bytes - context - 1) / context + ((bytes - context - 1) % context != 0) + 1;
}

std::uint64_t mix(std::uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

std::size_t shuffled_index(std::size_t index, std::size_t count, std::uint32_t seed,
                           std::uint64_t epoch) {
    if (count <= 1) {
        return index;
    }
    const auto entropy = mix(seed + epoch * 0x9e3779b97f4a7c15ull);
    auto stride = static_cast<std::size_t>(entropy % count);
    while (std::gcd(stride, count) != 1) {
        ++stride;
    }
    // Text imports are bounded to 1 GiB, so intermediate arithmetic fits in uint64_t.
    return static_cast<std::size_t>(
        (static_cast<std::uint64_t>(index) * stride + ((entropy >> 32) % count)) % count);
}

} // namespace

Dataset Dataset::from_text(std::string train, std::string validation, std::uint32_t shuffle_seed) {
    Dataset result;
    result.train_.bytes = train.size();
    result.validation_.bytes = validation.size();
    Utf8Stats scanner(result.stats_);
    scanner.add(train);
    scanner.finish();
    scanner.add(validation);
    scanner.finish();
    result.stats_.file_bytes = result.stats_.text_bytes;
    result.train_.text = std::move(train);
    result.validation_.text = std::move(validation);
    result.seed_ = shuffle_seed;
    result.set_identity();
    return result;
}

Dataset Dataset::open(const std::string& train_path, const std::string& validation_path,
                      const DatasetOptions& options) {
    if (options.context == 0 || options.context > 2048) {
        throw std::invalid_argument("Dataset context must be between 1 and 2048");
    }
    if (!validation_path.empty() && train_path == validation_path) {
        throw std::invalid_argument("Select different training and validation files");
    }
    Dataset result;
    result.seed_ = options.shuffle_seed;
    auto train_file = open_file(train_path);
    auto validation_file = validation_path.empty() ? std::ifstream{} : open_file(validation_path);
    const auto train_size = file_size(train_file);
    const auto validation_size = validation_path.empty() ? 0 : file_size(validation_file);
    result.stats_.file_bytes = static_cast<std::uint64_t>(train_size) + validation_size;
    if (options.format == DatasetFormat::Text) {
        if (train_size > (1ull << 30) || validation_size > (1ull << 30)) {
            throw std::runtime_error("TXT dataset exceeds the 1 GiB per-file limit");
        }
        Utf8Stats scanner(result.stats_);
        scan_file(train_file, 0, train_size, [&scanner](auto bytes) { scanner.add(bytes); });
        scanner.finish();
        if (!validation_path.empty()) {
            scan_file(validation_file, 0, validation_size,
                      [&scanner](auto bytes) { scanner.add(bytes); });
            scanner.finish();
        }
        result.train_.path = train_path;
        result.train_.bytes = train_size;
        result.validation_.path = validation_path;
        result.validation_.bytes = validation_size;
        if (validation_path.empty()) {
            const auto target =
                std::min(static_cast<std::size_t>(static_cast<std::uint64_t>(train_size) * 9 / 10),
                         train_size - std::min(train_size, options.context + 1));
            auto split = target;
            if (split != 0) {
                train_file.seekg(static_cast<std::streamoff>(split));
                while (split > 0 && continuation(static_cast<unsigned char>(train_file.get()))) {
                    --split;
                    train_file.seekg(static_cast<std::streamoff>(split));
                }
            }
            result.train_.bytes = split;
            result.validation_.path = train_path;
            result.validation_.offset = split;
            result.validation_.bytes = train_size - split;
        }
    } else {
        if (train_size > jsonl_limit || validation_size > jsonl_limit) {
            throw std::runtime_error("JSONL dataset exceeds the 1 MiB per-file limit");
        }
        auto key = hash_offset;
        add_hash(key, static_cast<std::uint64_t>(options.format));
        add_hash(key, options.text_field);
        add_hash(key, static_cast<std::uint64_t>(options.deduplicate));
        add_hash(key, train_size);
        scan_file(train_file, 0, train_size, [&key](auto bytes) { add_hash(key, bytes); });
        add_hash(key, validation_size);
        if (!validation_path.empty()) {
            scan_file(validation_file, 0, validation_size,
                      [&key](auto bytes) { add_hash(key, bytes); });
        }
        const bool may_cache = !options.cache_path.empty() && options.cache_path != train_path &&
                               options.cache_path != validation_path;
        Record train;
        Record validation;
        if (!may_cache ||
            !restore_cache(options.cache_path, key, result.stats_, train, validation)) {
            std::unordered_set<std::string> seen;
            const auto candidates = parse_jsonl(train_path, options, result.stats_, seen);
            if (validation_path.empty() && candidates.size() >= 2) {
                const auto split = std::min(candidates.size() * 9 / 10, candidates.size() - 1);
                train = combine_records(candidates, 0, split);
                validation = combine_records(candidates, split, candidates.size());
            } else {
                train = combine_records(candidates, 0, candidates.size());
                if (!validation_path.empty()) {
                    const auto held_out =
                        parse_jsonl(validation_path, options, result.stats_, seen);
                    validation = combine_records(held_out, 0, held_out.size());
                }
            }
            if (may_cache && train.text.size() > options.context &&
                validation.text.size() > options.context) {
                save_cache(options.cache_path, key, result.stats_, train, validation);
            }
        }
        Utf8Stats scanner(result.stats_);
        scanner.add(train.text);
        scanner.finish();
        scanner.add(validation.text);
        scanner.finish();
        result.train_ = {std::move(train.text), std::move(train.mask), {}, 0, 0};
        result.validation_ = {std::move(validation.text), std::move(validation.mask), {}, 0, 0};
        result.train_.bytes = result.train_.text.size();
        result.validation_.bytes = result.validation_.text.size();
    }
    if (result.train_.bytes <= options.context || result.validation_.bytes <= options.context) {
        const auto reason = result.stats_.issues.empty()
                                ? std::string{}
                                : " | line " + std::to_string(result.stats_.issues.front().line) +
                                      ": " + result.stats_.issues.front().message;
        throw std::runtime_error("Training and validation must each contain a full context window" +
                                 reason);
    }
    result.set_identity();
    return result;
}

void Dataset::set_identity() {
    id_ = hash_offset;
    for (const auto* source : {&train_, &validation_}) {
        add_hash(id_, source->bytes);
        if (source->path.empty()) {
            add_hash(id_, source->text);
        } else {
            auto file = open_file(source->path);
            scan_file(file, source->offset, source->bytes,
                      [this](auto bytes) { add_hash(id_, bytes); });
        }
    }
    if (!train_.mask.empty() || !validation_.mask.empty()) {
        add_hash(id_, "response-mask");
        add_hash(id_, train_.mask);
        add_hash(id_, validation_.mask);
    }
    if (seed_ != 0) {
        add_hash(id_, "shuffle");
        add_hash(id_, seed_);
    }
}

DatasetSequence Dataset::read_window(const Source& source, std::size_t position,
                                     std::size_t context) const {
    DatasetSequence sequence;
    std::string storage;
    std::string_view text;
    if (source.path.empty()) {
        if (!source.mask.empty() &&
            source.mask.find('\1', position + 1) >= position + context + 1) {
            auto target = source.mask.find('\1', position + 1);
            if (target == std::string::npos) {
                target = source.mask.rfind('\1');
            }
            if (target == std::string::npos || target == 0) {
                throw std::runtime_error("No supervised response targets");
            }
            position = std::min(target - 1, source.bytes - context - 1);
        }
        text = std::string_view(source.text).substr(position, context + 1);
        if (!source.mask.empty()) {
            const auto mask = std::string_view(source.mask).substr(position + 1, context);
            sequence.target_mask.assign(mask.begin(), mask.end());
        }
    } else {
        auto file = open_file(source.path);
        file.seekg(static_cast<std::streamoff>(source.offset + position));
        storage.resize(context + 1);
        if (!file.read(storage.data(), static_cast<std::streamsize>(storage.size()))) {
            throw std::runtime_error("Unable to read dataset window");
        }
        text = storage;
    }
    sequence.tokens.reserve(text.size());
    for (const unsigned char byte : text) {
        sequence.tokens.push_back(byte);
    }
    return sequence;
}

DatasetSequence Dataset::training_window(std::size_t position, std::size_t context,
                                         std::uint64_t epoch) const {
    const auto count = window_count(train_bytes(), context);
    const auto last = train_bytes() - context - 1;
    if (position > last) {
        throw std::out_of_range("Training position lies outside the dataset");
    }
    if (seed_ != 0) {
        const auto index = position == last ? count - 1 : position / context;
        position = std::min(last, shuffled_index(index, count, seed_, epoch) * context);
    }
    return read_window(train_, position, context);
}

std::size_t Dataset::next_position(std::size_t position, std::size_t context) const {
    window_count(train_bytes(), context);
    const auto last = train_bytes() - context - 1;
    return position >= last ? 0 : position + std::min(context, last - position);
}

std::vector<DatasetSequence> Dataset::validation_windows(std::size_t context,
                                                         std::size_t max_windows) const {
    const auto total = window_count(validation_bytes(), context);
    const auto count = std::min({total, max_windows, std::size_t{64}});
    std::vector<DatasetSequence> result;
    result.reserve(count);
    const auto last = validation_bytes() - context - 1;
    for (std::size_t index = 0; index < count; ++index) {
        const auto sample = count == 1
                                ? 0
                                : static_cast<std::size_t>(static_cast<std::uint64_t>(index) *
                                                           (total - 1) / (count - 1));
        result.push_back(read_window(validation_, std::min(last, sample * context), context));
    }
    return result;
}

} // namespace st
