#pragma once

#include "st/train.hpp"

#include <cmath>
#include <vector>

namespace st {

inline bool linear_backend_parity(LinearBackend& backend) {
    constexpr std::size_t rows = 9, input = 11, output = 7;
    std::vector<float> x(rows * input), w(input * output), dy(rows * output);
    std::vector<float> y(dy.size()), dx(x.size()), dw(w.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin(static_cast<float>(i));
    for (std::size_t i = 0; i < w.size(); ++i)
        w[i] = std::cos(static_cast<float>(i) / 3);
    for (std::size_t i = 0; i < dy.size(); ++i)
        dy[i] = std::sin(static_cast<float>(i) / 7);

    if (!backend.forward(x.data(), w.data(), y.data(), rows, input, output) ||
        !backend.backward(x.data(), w.data(), dy.data(), dx.data(), dw.data(), rows, input, output))
        return false;

    constexpr float tolerance = 0.00005f;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < output; ++column) {
            float expected = 0;
            for (std::size_t k = 0; k < input; ++k)
                expected += x[row * input + k] * w[k * output + column];
            if (!(std::abs(y[row * output + column] - expected) <= tolerance))
                return false;
        }
        for (std::size_t column = 0; column < input; ++column) {
            float expected = 0;
            for (std::size_t k = 0; k < output; ++k)
                expected += dy[row * output + k] * w[column * output + k];
            if (!(std::abs(dx[row * input + column] - expected) <= tolerance))
                return false;
        }
    }
    for (std::size_t row = 0; row < input; ++row) {
        for (std::size_t column = 0; column < output; ++column) {
            float expected = 0;
            for (std::size_t k = 0; k < rows; ++k)
                expected += x[k * input + row] * dy[k * output + column];
            if (!(std::abs(dw[row * output + column] - expected) <= tolerance))
                return false;
        }
    }
    return true;
}

} // namespace st
