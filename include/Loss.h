//2-12-2026 Aangepast


#pragma once

#include "Tensor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

inline float mean_squared_error(
    const Tensor& predictions,
    const Tensor& targets
) {
    if (predictions.shape() != targets.shape()) {
        throw std::invalid_argument(
            "Predictions and targets must have the same shape"
        );
    }

    if (predictions.size() == 0) {
        throw std::invalid_argument(
            "Cannot calculate MSE for empty tensors"
        );
    }

    float sum = 0.0f;

    for (std::size_t i = 0; i < predictions.size(); ++i) {
        const float difference =
            predictions.data()[i] - targets.data()[i];

        sum += difference * difference;
    }

    return sum / static_cast<float>(predictions.size());
}

inline Tensor mean_squared_error_backward(
    const Tensor& predictions,
    const Tensor& targets
) {
    if (predictions.shape() != targets.shape()) {
        throw std::invalid_argument(
            "Predictions and targets must have the same shape"
        );
    }

    if (predictions.size() == 0) {
        throw std::invalid_argument(
            "Cannot calculate MSE gradients for empty tensors"
        );
    }

    const float factor =
        2.0f / static_cast<float>(predictions.size());

    std::vector<float> gradients(predictions.size());

    for (std::size_t i = 0; i < predictions.size(); ++i) {
        gradients[i] = factor *
            (predictions.data()[i] - targets.data()[i]);
    }

    return Tensor(
        std::move(gradients),
        predictions.shape()
    );
}

// Cross-Entropy loss for 1D and 2D probability tensors.
// Targets must contain valid probability distributions.
inline float cross_entropy(
    const Tensor& predictions,
    const Tensor& targets
) {
    if (predictions.shape() != targets.shape()) {
        throw std::invalid_argument(
            "Predictions and targets must have the same shape"
        );
    }

    const auto& shape = predictions.shape();

    if (shape.size() != 1 && shape.size() != 2) {
        throw std::invalid_argument(
            "Cross-Entropy supports only 1D and 2D tensors"
        );
    }

    const std::size_t rows =
        shape.size() == 1 ? 1 : shape[0];

    const std::size_t columns =
        shape.size() == 1 ? shape[0] : shape[1];

    if (rows == 0 || columns == 0) {
        throw std::invalid_argument(
            "Cross-Entropy cannot process empty tensors"
        );
    }

    constexpr float epsilon = 1e-7f;
    constexpr float tolerance = 1e-4f;

    float total_loss = 0.0f;

    for (std::size_t row = 0; row < rows; ++row) {
        float prediction_sum = 0.0f;
        float target_sum = 0.0f;

        for (std::size_t column = 0; column < columns; ++column) {
            const std::size_t index = row * columns + column;

            const float prediction = predictions.data()[index];
            const float target = targets.data()[index];

            if (!std::isfinite(prediction) ||
                prediction < 0.0f || prediction > 1.0f) {
                throw std::invalid_argument(
                    "Predictions must be valid probabilities"
                );
            }

            if (!std::isfinite(target) ||
                target < 0.0f || target > 1.0f) {
                throw std::invalid_argument(
                    "Targets must be valid probabilities"
                );
            }

            prediction_sum += prediction;
            target_sum += target;

            total_loss -= target *
                std::log(std::max(prediction, epsilon));
        }

        if (std::fabs(prediction_sum - 1.0f) > tolerance ||
            std::fabs(target_sum - 1.0f) > tolerance) {
            throw std::invalid_argument(
                "Each prediction and target row must sum to 1"
            );
        }
    }

    return total_loss / static_cast<float>(rows);
}

// Gradient of Cross-Entropy with respect to probabilities.
inline Tensor cross_entropy_backward(
    const Tensor& predictions,
    const Tensor& targets
) {
    if (predictions.shape() != targets.shape()) {
        throw std::invalid_argument(
            "Predictions and targets must have the same shape"
        );
    }

    const auto& shape = predictions.shape();

    if (shape.size() != 1 && shape.size() != 2) {
        throw std::invalid_argument(
            "Cross-Entropy supports only 1D and 2D tensors"
        );
    }

    const std::size_t rows =
        shape.size() == 1 ? 1 : shape[0];

    const std::size_t columns =
        shape.size() == 1 ? shape[0] : shape[1];

    if (rows == 0 || columns == 0) {
        throw std::invalid_argument(
            "Cross-Entropy cannot process empty tensors"
        );
    }

    constexpr float epsilon = 1e-7f;

    std::vector<float> gradients(predictions.size());

    for (std::size_t i = 0; i < predictions.size(); ++i) {
        const float prediction = predictions.data()[i];
        const float target = targets.data()[i];

        if (!std::isfinite(prediction) ||
            prediction < 0.0f || prediction > 1.0f ||
            !std::isfinite(target) ||
            target < 0.0f || target > 1.0f) {
            throw std::invalid_argument(
                "Invalid prediction or target probability"
            );
        }

        gradients[i] =
            -target /
            (std::max(prediction, epsilon) *
             static_cast<float>(rows));
    }

    return Tensor(std::move(gradients), shape);
}


// Combined Softmax + Cross-Entropy gradient.
// Calculates the gradient with respect to the logits.
// Predictions must already contain Softmax probabilities.
inline Tensor softmax_cross_entropy_backward(
    const Tensor& predictions,
    const Tensor& targets
) {
    if (predictions.shape() != targets.shape()) {
        throw std::invalid_argument(
            "Predictions and targets must have the same shape"
        );
    }

    const auto& shape = predictions.shape();

    if (shape.size() != 1 && shape.size() != 2) {
        throw std::invalid_argument(
            "Softmax Cross-Entropy supports only 1D and 2D tensors"
        );
    }

    const std::size_t rows =
        shape.size() == 1 ? 1 : shape[0];

    const std::size_t columns =
        shape.size() == 1 ? shape[0] : shape[1];

    if (rows == 0 || columns == 0) {
        throw std::invalid_argument(
            "Softmax Cross-Entropy cannot process empty tensors"
        );
    }

    constexpr float tolerance = 1e-4f;

    std::vector<float> gradients(predictions.size());

    for (std::size_t row = 0; row < rows; ++row) {
        float prediction_sum = 0.0f;
        float target_sum = 0.0f;

        for (std::size_t column = 0; column < columns; ++column) {
            const std::size_t index = row * columns + column;

            const float prediction = predictions.data()[index];
            const float target = targets.data()[index];

            if (!std::isfinite(prediction) ||
                prediction < 0.0f || prediction > 1.0f ||
                !std::isfinite(target) ||
                target < 0.0f || target > 1.0f) {
                throw std::invalid_argument(
                    "Invalid prediction or target probability"
                );
            }

            prediction_sum += prediction;
            target_sum += target;

            gradients[index] =
                (prediction - target) /
                static_cast<float>(rows);
        }

        if (std::fabs(prediction_sum - 1.0f) > tolerance ||
            std::fabs(target_sum - 1.0f) > tolerance) {
            throw std::invalid_argument(
                "Each prediction and target row must sum to 1"
            );
        }
    }

    return Tensor(std::move(gradients), shape);
}
