#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace studio {

inline constexpr int kScreenWidth = 1280;
inline constexpr int kScreenHeight = 720;
inline constexpr int kColumns = 5;
inline constexpr int kRows = 2;
inline constexpr int kActionCount = kColumns * kRows;

struct Rect {
    int x;
    int y;
    int w;
    int h;
};

constexpr Rect action_bounds(int index) {
    return {44 + 241 * (index % kColumns), 492 + 56 * (index / kColumns), 228, 46};
}

constexpr int hit_action(int x, int y) {
    for (int i = 0; i < kActionCount; ++i) {
        const auto bounds = action_bounds(i);
        if (x >= bounds.x && x < bounds.x + bounds.w && y >= bounds.y && y < bounds.y + bounds.h) {
            return i;
        }
    }
    return -1;
}

constexpr int move_action(int index, int dx, int dy) {
    const int column = (index % kColumns + dx + kColumns) % kColumns;
    const int row = (index / kColumns + dy + kRows) % kRows;
    return row * kColumns + column;
}

inline bool valid_utf8(std::string_view text) {
    for (std::size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i++]);
        if (first < 0x80) {
            continue;
        }
        int extra;
        unsigned value;
        unsigned minimum;
        if (first >= 0xc2 && first <= 0xdf) {
            extra = 1;
            minimum = 0x80;
            value = first & 0x1f;
        } else if (first >= 0xe0 && first <= 0xef) {
            extra = 2;
            minimum = 0x800;
            value = first & 0x0f;
        } else if (first >= 0xf0 && first <= 0xf4) {
            extra = 3;
            minimum = 0x10000;
            value = first & 0x07;
        } else {
            return false;
        }
        if (static_cast<std::size_t>(extra) > text.size() - i) {
            return false;
        }
        while (extra-- > 0) {
            const auto part = static_cast<unsigned char>(text[i++]);
            if ((part & 0xc0) != 0x80) {
                return false;
            }
            value = (value << 6) | (part & 0x3f);
        }
        if (value < minimum || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff)) {
            return false;
        }
    }
    return true;
}

inline std::vector<std::uint16_t> byte_tokens(std::string_view text) {
    std::vector<std::uint16_t> tokens;
    tokens.reserve(text.size());
    for (const unsigned char byte : text) {
        tokens.push_back(byte);
    }
    return tokens;
}

inline std::vector<std::uint16_t> sequence(std::string_view data, std::size_t position,
                                           std::size_t context) {
    if (context == 0 || data.size() <= context) {
        throw std::invalid_argument("dataset must contain more bytes than the context");
    }
    return byte_tokens(data.substr(position % (data.size() - context), context + 1));
}

inline std::size_t next_position(std::size_t position, std::size_t size, std::size_t context) {
    const auto last = size - context - 1;
    return position >= last ? 0 : position + std::min(context, last - position);
}

inline std::uint64_t dataset_id(std::string_view train, std::string_view validation) {
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto split : {train, validation}) {
        const std::uint64_t length = split.size();
        for (unsigned shift = 0; shift < 64; shift += 8) {
            hash = (hash ^ ((length >> shift) & 0xff)) * 1099511628211ull;
        }
        for (const unsigned char byte : split) {
            hash = (hash ^ byte) * 1099511628211ull;
        }
    }
    return hash;
}

inline std::array<std::uint32_t, 6> model_fields(std::string_view text) {
    std::array<std::uint32_t, 6> fields{};
    for (auto& field : fields) {
        const auto first = text.find_first_not_of(' ');
        if (first == std::string_view::npos) {
            throw std::invalid_argument("expected six integers");
        }
        text.remove_prefix(first);
        const char* end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, field);
        if (result.ec != std::errc{} || (result.ptr != end && *result.ptr != ' ')) {
            throw std::invalid_argument("expected six unsigned integers separated by spaces");
        }
        text.remove_prefix(static_cast<std::size_t>(result.ptr - text.data()));
    }
    if (text.find_first_not_of(' ') != std::string_view::npos) {
        throw std::invalid_argument("expected six integers");
    }
    return fields;
}

} // namespace studio
