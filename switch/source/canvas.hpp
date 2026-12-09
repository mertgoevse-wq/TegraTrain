#pragma once

#include "studio.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace studio {

using Color = std::uint32_t;
constexpr Color rgba(unsigned r, unsigned g, unsigned b) {
    return r | (g << 8) | (b << 16) | 0xff000000;
}

inline constexpr Color graphite = rgba(15, 19, 23);
inline constexpr Color panel = rgba(24, 31, 37);
inline constexpr Color selected = rgba(28, 53, 55);
inline constexpr Color rule = rgba(56, 70, 79);
inline constexpr Color foreground = rgba(235, 243, 244);
inline constexpr Color secondary = rgba(170, 192, 196);
inline constexpr Color accent = rgba(107, 233, 207);
inline constexpr Color warning = rgba(255, 194, 138);

using Glyph = std::array<unsigned char, 7>;

inline char32_t take_glyph(std::string_view& text) {
    const auto first = static_cast<unsigned char>(text.front());
    text.remove_prefix(1);
    if (first < 0x80) {
        return first;
    }
    if (first < 0xc2 || first > 0xf4) {
        return U'?';
    }
    const int extra = first < 0xe0 ? 1 : (first < 0xf0 ? 2 : 3);
    char32_t value = first & (0x7fU >> (extra + 1));
    for (int i = 0; i < extra; ++i) {
        if (text.empty() || (static_cast<unsigned char>(text.front()) & 0xc0) != 0x80) {
            return U'?';
        }
        value = (value << 6) | (static_cast<unsigned char>(text.front()) & 0x3f);
        text.remove_prefix(1);
    }
    constexpr char32_t minimum[]{0, 0x80, 0x800, 0x10000};
    return value < minimum[extra] || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff)
               ? U'?'
               : value;
}

constexpr Glyph glyph(char32_t c) {
    switch (c) {
    case 'A':
        return {14, 17, 17, 31, 17, 17, 17};
    case 'B':
        return {30, 17, 17, 30, 17, 17, 30};
    case 'C':
        return {14, 17, 16, 16, 16, 17, 14};
    case 'D':
        return {30, 17, 17, 17, 17, 17, 30};
    case 'E':
        return {31, 16, 16, 30, 16, 16, 31};
    case 'F':
        return {31, 16, 16, 30, 16, 16, 16};
    case 'G':
        return {14, 17, 16, 23, 17, 17, 15};
    case 'H':
        return {17, 17, 17, 31, 17, 17, 17};
    case 'I':
        return {14, 4, 4, 4, 4, 4, 14};
    case 'J':
        return {7, 2, 2, 2, 2, 18, 12};
    case 'K':
        return {17, 18, 20, 24, 20, 18, 17};
    case 'L':
        return {16, 16, 16, 16, 16, 16, 31};
    case 'M':
        return {17, 27, 21, 21, 17, 17, 17};
    case 'N':
        return {17, 25, 21, 19, 17, 17, 17};
    case 'O':
        return {14, 17, 17, 17, 17, 17, 14};
    case 'P':
        return {30, 17, 17, 30, 16, 16, 16};
    case 'Q':
        return {14, 17, 17, 17, 21, 18, 13};
    case 'R':
        return {30, 17, 17, 30, 20, 18, 17};
    case 'S':
        return {15, 16, 16, 14, 1, 1, 30};
    case 'T':
        return {31, 4, 4, 4, 4, 4, 4};
    case 'U':
        return {17, 17, 17, 17, 17, 17, 14};
    case 'V':
        return {17, 17, 17, 17, 17, 10, 4};
    case 'W':
        return {17, 17, 17, 21, 21, 21, 10};
    case 'X':
        return {17, 17, 10, 4, 10, 17, 17};
    case 'Y':
        return {17, 17, 10, 4, 4, 4, 4};
    case 'Z':
        return {31, 1, 2, 4, 8, 16, 31};
    case 'a':
        return {0, 0, 14, 1, 15, 17, 15};
    case 'b':
        return {16, 16, 22, 25, 17, 17, 30};
    case 'c':
        return {0, 0, 14, 16, 16, 17, 14};
    case 'd':
        return {1, 1, 13, 19, 17, 17, 15};
    case 'e':
        return {0, 0, 14, 17, 31, 16, 14};
    case 'f':
        return {6, 9, 8, 28, 8, 8, 8};
    case 'g':
        return {0, 13, 19, 17, 15, 1, 14};
    case 'h':
        return {16, 16, 22, 25, 17, 17, 17};
    case 'i':
        return {4, 0, 12, 4, 4, 4, 14};
    case 'j':
        return {2, 0, 6, 2, 2, 18, 12};
    case 'k':
        return {16, 16, 18, 20, 24, 20, 18};
    case 'l':
        return {12, 4, 4, 4, 4, 4, 14};
    case 'm':
        return {0, 0, 26, 21, 21, 21, 17};
    case 'n':
        return {0, 0, 22, 25, 17, 17, 17};
    case 'o':
        return {0, 0, 14, 17, 17, 17, 14};
    case 'p':
        return {0, 30, 17, 17, 30, 16, 16};
    case 'q':
        return {0, 15, 17, 17, 15, 1, 1};
    case 'r':
        return {0, 0, 22, 25, 16, 16, 16};
    case 's':
        return {0, 0, 15, 16, 14, 1, 30};
    case 't':
        return {8, 8, 28, 8, 8, 9, 6};
    case 'u':
        return {0, 0, 17, 17, 17, 19, 13};
    case 'v':
        return {0, 0, 17, 17, 17, 10, 4};
    case 'w':
        return {0, 0, 17, 17, 21, 21, 10};
    case 'x':
        return {0, 0, 17, 10, 4, 10, 17};
    case 'y':
        return {0, 17, 17, 17, 15, 1, 14};
    case 'z':
        return {0, 0, 31, 2, 4, 8, 31};
    case U'ä':
        return {10, 0, 14, 1, 15, 17, 15};
    case U'ö':
        return {10, 0, 14, 17, 17, 17, 14};
    case U'ü':
        return {10, 0, 17, 17, 17, 19, 13};
    case U'Ä':
        return {10, 0, 14, 17, 31, 17, 17};
    case U'Ö':
        return {10, 0, 14, 17, 17, 17, 14};
    case U'Ü':
        return {10, 0, 17, 17, 17, 17, 14};
    case U'ß':
        return {12, 18, 18, 28, 18, 18, 28};
    case '0':
        return {14, 17, 19, 21, 25, 17, 14};
    case '1':
        return {4, 12, 4, 4, 4, 4, 14};
    case '2':
        return {14, 17, 1, 2, 4, 8, 31};
    case '3':
        return {30, 1, 1, 14, 1, 1, 30};
    case '4':
        return {2, 6, 10, 18, 31, 2, 2};
    case '5':
        return {31, 16, 16, 30, 1, 1, 30};
    case '6':
        return {14, 16, 16, 30, 17, 17, 14};
    case '7':
        return {31, 1, 2, 4, 8, 8, 8};
    case '8':
        return {14, 17, 17, 14, 17, 17, 14};
    case '9':
        return {14, 17, 17, 15, 1, 1, 14};
    case '-':
        return {0, 0, 0, 31, 0, 0, 0};
    case '.':
        return {0, 0, 0, 0, 0, 0, 4};
    case ',':
        return {0, 0, 0, 0, 0, 4, 8};
    case '/':
        return {1, 2, 2, 4, 8, 8, 16};
    case ':':
        return {0, 4, 0, 0, 4, 0, 0};
    case '+':
        return {0, 4, 4, 31, 4, 4, 0};
    case '=':
        return {0, 0, 31, 0, 31, 0, 0};
    case '<':
        return {0, 2, 4, 8, 4, 2, 0};
    case '>':
        return {0, 8, 4, 2, 4, 8, 0};
    case '%':
        return {24, 25, 2, 4, 8, 19, 3};
    case '[':
        return {14, 8, 8, 8, 8, 8, 14};
    case ']':
        return {14, 2, 2, 2, 2, 2, 14};
    case '_':
        return {0, 0, 0, 0, 0, 0, 31};
    case '|':
        return {4, 4, 4, 4, 4, 4, 4};
    case '\'':
        return {4, 4, 8, 0, 0, 0, 0};
    case '"':
        return {10, 10, 0, 0, 0, 0, 0};
    case '!':
        return {4, 4, 4, 4, 4, 0, 4};
    case ' ':
        return {};
    default:
        return {14, 17, 2, 4, 4, 0, 4};
    }
}

struct Canvas {
    Color* pixels;
    int stride;

    void fill(Rect r, Color color) const {
        const int right = std::min(r.x + r.w, kScreenWidth);
        const int bottom = std::min(r.y + r.h, kScreenHeight);
        for (int y = std::max(r.y, 0); y < bottom; ++y) {
            if (const int left = std::max(r.x, 0); left < right) {
                std::fill(pixels + y * stride + left, pixels + y * stride + right, color);
            }
        }
    }

    void box(Rect r, Color background, Color border = rule) const {
        fill(r, border);
        fill({r.x + 1, r.y + 1, r.w - 2, r.h - 2}, background);
    }

    void line(int x, int y, int end_x, int end_y, Color color) const {
        const int dx = std::abs(end_x - x);
        const int dy = -std::abs(end_y - y);
        const int sx = x < end_x ? 1 : -1;
        const int sy = y < end_y ? 1 : -1;
        int error = dx + dy;
        while (true) {
            fill({x, y, 2, 2}, color);
            if (x == end_x && y == end_y) {
                return;
            }
            const int double_error = 2 * error;
            if (double_error >= dy) {
                error += dy;
                x += sx;
            }
            if (double_error <= dx) {
                error += dx;
                y += sy;
            }
        }
    }

    void text(int x, int y, std::string_view value, int scale, Color color = foreground) const {
        while (!value.empty()) {
            const auto bitmap = glyph(take_glyph(value));
            for (int row = 0; row < 7; ++row) {
                for (int column = 0; column < 5; ++column) {
                    if ((bitmap[row] & (16 >> column)) != 0) {
                        fill({x + column * scale, y + row * scale, scale, scale}, color);
                    }
                }
            }
            x += 6 * scale;
        }
    }
};

} // namespace studio
