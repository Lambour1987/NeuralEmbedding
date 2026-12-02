//28-10-2026
//25-11-26 aangepast
//2-12-2026 aangepast


#pragma once

#include "Tensor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

inline Tensor relu(const Tensor& input) {
    std::vector<float> result = input.data();

    for (float& value : result) {
        if (value < 0.0f) {
            value = 0.0f;
        }
    }

    return Tensor(std::move(result), input.shape());
}

inline Tensor leaky_relu(
    const Tensor& input,
    float negative_slope = 0.01f
) {
    std::vector<float> result = input.data();

    for (float& value : result) {
        if (value < 0.0f) {
            value *= negative_slope;
        }
    }

    return Tensor(std::move(result), input.shape());
}

inline Tensor sigmoid(const Tensor& input) {
    std::vector<float> result = input.data();

    for (float& value : result) {
        if (value >= 0.0f) {
            value = 1.0f / (1.0f + std::exp(-value));
        }
        else {
            const float exp_value = std::exp(value);
            value = exp_value / (1.0f + exp_value);
        }
    }

    return Tensor(std::move(result), input.shape());
}

inline Tensor tanh_activation(const Tensor& input) {
    std::vector<float> result = input.data();

    for (float& value : result) {
        value = std::tanh(value);
    }

    return Tensor(std::move(result), input.shape());
}

// Softmax: supports 1D tensors and row-wise 2D tensors.
inline Tensor softmax(const Tensor& input) {
    const auto& shape = input.shape();

    if (shape.size() != 1 && shape.size() != 2) {
        throw std::invalid_argument(
            "Softmax supports only 1D and 2D tensors"
        );
    }

    std::vector<float> result = input.data();

    if (shape.size() == 1) {
        if (result.empty()) {
            throw std::invalid_argument(
                "Softmax cannot process an empty vector"
            );
        }

        const float max_value =
            *std::max_element(result.begin(), result.end());

        float sum = 0.0f;

        for (float& value : result) {
            value = std::exp(value - max_value);
            sum += value;
        }

        for (float& value : result) {
            value /= sum;
        }
    }
    else {
        const std::size_t rows = shape[0];
        const std::size_t columns = shape[1];

        if (columns == 0 && rows > 0) {
            throw std::invalid_argument(
                "Softmax cannot process rows with zero columns"
            );
        }

        for (std::size_t row = 0; row < rows; ++row) {
            const std::size_t start = row * columns;
            const std::size_t end = start + columns;

            auto first = result.begin() + start;
            auto last = result.begin() + end;

            const float max_value =
                *std::max_element(first, last);

            float sum = 0.0f;

            for (auto it = first; it != last; ++it) {
                *it = std::exp(*it - max_value);
                sum += *it;
            }

            for (auto it = first; it != last; ++it) {
                *it /= sum;
            }
        }
    }

    return Tensor(std::move(result), shape);
}
