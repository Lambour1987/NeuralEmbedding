//2-12-2026 Aangepast
//5-12-2026 Copmleet vervangen


// 05-12-2026
// Improved numerical precision and consistent probability validation.

#pragma once

#include "Tensor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

// Mean Squared Error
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

    double sum = 0.0;

    for (std::size_t i = 0; i < predictions.size(); ++i) {
        const double difference =
            static_cast<double>(predictions.data()[i]) -
            static_cast<double>(targets.data()[i]);

        sum += difference * difference;
    }

    return static_cast<float>(
        sum / static_cast<double>(predictions.size())
    );
}

// Mean Squared Error gradient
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
// Predictions and targets must contain valid probability distributions.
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

    constexpr double epsilon = 1e-7;
    constexpr double tolerance = 1e-4;

    double total_loss = 0.0;

    for (std::size_t row = 0; row < rows; ++row) {
        double prediction_sum = 0.0;
        double target_sum = 0.0;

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

            prediction_sum += static_cast<double>(prediction);
            target_sum += static_cast<double>(target);

            total_loss -= static_cast<double>(target) *
                std::log(std::max(
                    static_cast<double>(prediction),
                    epsilon
                ));
        }

        if (std::fabs(prediction_sum - 1.0) > tolerance ||
            std::fabs(target_sum - 1.0) > tolerance) {
            throw std::invalid_argument(
                "Each prediction and target row must sum to 1"
            );
        }
    }

    return static_cast<float>(
        total_loss / static_cast<double>(rows)
    );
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

    constexpr double epsilon = 1e-7;
    constexpr double tolerance = 1e-4;

    std::vector<float> gradients(predictions.size());

    for (std::size_t row = 0; row < rows; ++row) {
        double prediction_sum = 0.0;
        double target_sum = 0.0;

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

            prediction_sum += static_cast<double>(prediction);
            target_sum += static_cast<double>(target);

            const double gradient =
                -static_cast<double>(target) /
                (std::max(
                    static_cast<double>(prediction),
                    epsilon
                ) * static_cast<double>(rows));

            gradients[index] = static_cast<float>(gradient);
        }

        if (std::fabs(prediction_sum - 1.0) > tolerance ||
            std::fabs(target_sum - 1.0) > tolerance) {
            throw std::invalid_argument(
                "Each prediction and target row must sum to 1"
            );
        }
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

    constexpr double tolerance = 1e-4;

    std::vector<float> gradients(predictions.size());

    for (std::size_t row = 0; row < rows; ++row) {
        double prediction_sum = 0.0;
        double target_sum = 0.0;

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

            prediction_sum += static_cast<double>(prediction);
            target_sum += static_cast<double>(target);

            const double gradient =
                (static_cast<double>(prediction) -
                 static_cast<double>(target)) /
                static_cast<double>(rows);

            gradients[index] = static_cast<float>(gradient);
        }

        if (std::fabs(prediction_sum - 1.0) > tolerance ||
            std::fabs(target_sum - 1.0) > tolerance) {
            throw std::invalid_argument(
                "Each prediction and target row must sum to 1"
            );
        }
    }

    return Tensor(std::move(gradients), shape);
}

