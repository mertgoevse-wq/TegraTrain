#include "studio.hpp"

#include <cassert>
#include <stdexcept>

int main() {
    using namespace studio;

    static_assert(kScreenWidth == 1280 && kScreenHeight == 720);
    for (int i = 0; i < kActionCount; ++i) {
        const auto bounds = action_bounds(i);
        assert(hit_action(bounds.x + bounds.w / 2, bounds.y + bounds.h / 2) == i);
        assert(hit_action(bounds.x + bounds.w, bounds.y) == -1);
    }
    assert(hit_action(0, 0) == -1);
    assert(move_action(4, 1, 0) == 0);
    assert(move_action(0, 0, -1) == 5);
    assert(move_action(9, -1, 0) == 8);

    assert(valid_utf8("hello\ncaf\xc3\xa9\n\xf0\x9f\x8c\x8d"));
    assert(!valid_utf8("\xc0\xaf"));
    assert(!valid_utf8("\xed\xa0\x80"));
    assert(!valid_utf8("\xf4\x90\x80\x80"));
    assert(!valid_utf8("\xe2\x82"));
    assert(!valid_utf8("\x80"));

    assert((byte_tokens("A\xc3\xa9") == std::vector<std::uint16_t>{65, 195, 169}));
    assert((sequence("abcde", 3, 3) == std::vector<std::uint16_t>{98, 99, 100, 101}));
    assert((sequence("abcde", 0, 3) == std::vector<std::uint16_t>{97, 98, 99, 100}));
    assert(next_position(0, 5, 3) == 1);
    assert(next_position(1, 5, 3) == 0);
    assert(next_position(0, 4, 3) == 0);
    assert(dataset_id("train", "validation") != dataset_id("other", "validation"));
    assert(dataset_id("a", "bc") != dataset_id("ab", "c"));
    assert(
        (model_fields(" 16  32 4 64 1 23 ") == std::array<std::uint32_t, 6>{16, 32, 4, 64, 1, 23}));

    for (const auto invalid : {"16 32 4 64 1", "16 32 4 64 1 2 3", "16 32 -4 64 1 2",
                               "32x 32 4 64 1 2", "16 32 4 64 1 4294967296"}) {
        bool rejected = false;
        try {
            (void)model_fields(invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }

    bool short_input_rejected = false;
    try {
        (void)sequence("ab", 0, 3);
    } catch (const std::invalid_argument&) {
        short_input_rejected = true;
    }
    assert(short_input_rejected);
}
