//4-12-2026


#pragma once

#include "Loss.h"
#include "Sequential.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

class Evaluator {
public:
    // Regression: Mean Squared Error
    float evaluate_mse(
        Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets
    ) const {
        validate_dataset(network, inputs, targets);

        float total_loss = 0.0f;

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const Tensor predictions = network.forward(inputs[i]);

            for (float value : predictions.data()) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument(
                        "Predictions must contain finite values"
                    );
                }
            }

            for (float value : targets[i].data()) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument(
                        "Targets must contain finite values"
                    );
                }
            }

            const float sample_loss = mean_squared_error(
                predictions,
                targets[i]
            );

            if (!std::isfinite(sample_loss)) {
                throw std::invalid_argument(
                    "MSE calculation produced a non-finite value"
                );
            }

            total_loss += sample_loss;

            if (!std::isfinite(total_loss)) {
                throw std::invalid_argument(
                    "MSE accumulation produced a non-finite value"
                );
            }
        }

        const float average_loss =
            total_loss / static_cast<float>(inputs.size());

        if (!std::isfinite(average_loss)) {
            throw std::invalid_argument(
                "Average MSE produced a non-finite value"
            );
        }

        return average_loss;
    }

    // Regression: Mean Absolute Error
    float evaluate_mae(
        Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets
    ) const {
        validate_dataset(network, inputs, targets);

        float total_error = 0.0f;

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const Tensor predictions = network.forward(inputs[i]);
            const Tensor& target = targets[i];

            if (predictions.shape() != target.shape()) {
                throw std::invalid_argument(
                    "Predictions and targets must have the same shape"
                );
            }

            if (predictions.size() == 0) {
                throw std::invalid_argument(
                    "Cannot evaluate empty prediction tensors"
                );
            }

            float sample_error = 0.0f;

            for (std::size_t j = 0; j < predictions.size(); ++j) {
                const float prediction = predictions.data()[j];
                const float expected = target.data()[j];

                if (!std::isfinite(prediction) ||
                    !std::isfinite(expected)) {
                    throw std::invalid_argument(
                        "MAE requires finite values"
                    );
                }

                sample_error += std::fabs(prediction - expected);

                if (!std::isfinite(sample_error)) {
                    throw std::invalid_argument(
                        "MAE sample accumulation produced a non-finite value"
                    );
                }
            }

            const float average_sample_error =
                sample_error / static_cast<float>(predictions.size());

            if (!std::isfinite(average_sample_error)) {
                throw std::invalid_argument(
                    "Average sample MAE produced a non-finite value"
                );
            }

            total_error += average_sample_error;

            if (!std::isfinite(total_error)) {
                throw std::invalid_argument(
                    "MAE accumulation produced a non-finite value"
                );
            }
        }

        const float average_error =
            total_error / static_cast<float>(inputs.size());

        if (!std::isfinite(average_error)) {
            throw std::invalid_argument(
                "Average MAE produced a non-finite value"
            );
        }

        return average_error;
    }

    // Regression: Root Mean Squared Error
    float evaluate_rmse(
        Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets
    ) const {
        return std::sqrt(
            evaluate_mse(network, inputs, targets)
        );
    }

    // Classification: Accuracy
    float evaluate_accuracy(
        Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets
    ) const {
        validate_dataset(network, inputs, targets);

        std::size_t correct_predictions = 0;

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const Tensor logits = network.forward(inputs[i]);

            const std::size_t predicted_class =
                get_predicted_class(logits);

            const std::size_t actual_class =
                get_target_class(targets[i], logits.size());

            if (predicted_class == actual_class) {
                ++correct_predictions;
            }
        }

        return static_cast<float>(correct_predictions) /
            static_cast<float>(inputs.size());
    }

    // Classification: Cross-Entropy
    // Network outputs must be logits, not Softmax probabilities.
    float evaluate_cross_entropy(
        Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets
    ) const {
        validate_dataset(network, inputs, targets);

        double total_loss = 0.0;

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const Tensor logits = network.forward(inputs[i]);

            // Validates output shape and finite values.
            get_predicted_class(logits);

            const std::size_t actual_class =
                get_target_class(targets[i], logits.size());

            const auto& values = logits.data();

            const double max_logit = static_cast<double>(
                *std::max_element(values.begin(), values.end())
            );

            double exponential_sum = 0.0;

            for (float value : values) {
                exponential_sum += std::exp(
                    static_cast<double>(value) - max_logit
                );
            }

            const double sample_loss =
                max_logit +
                std::log(exponential_sum) -
                static_cast<double>(values[actual_class]);

            if (!std::isfinite(sample_loss) || sample_loss < 0.0) {
                throw std::invalid_argument(
                    "Cross-Entropy calculation produced an invalid value"
                );
            }

            total_loss += sample_loss;

            if (!std::isfinite(total_loss)) {
                throw std::invalid_argument(
                    "Cross-Entropy accumulation produced a non-finite value"
                );
            }
        }

        const double average_loss =
            total_loss / static_cast<double>(inputs.size());

        if (!std::isfinite(average_loss) ||
            average_loss > static_cast<double>(
                std::numeric_limits<float>::max()
            )) {
            throw std::invalid_argument(
                "Average Cross-Entropy produced an invalid value"
            );
        }

        return static_cast<float>(average_loss);
    }

    // Classification: Confusion Matrix
    // Rows = actual classes
    // Columns = predicted classes
    std::vector<std::vector<std::size_t>>
    evaluate_confusion_matrix(
        Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets,
        std::size_t number_of_classes
    ) const {
        validate_dataset(network, inputs, targets);

        if (number_of_classes == 0) {
            throw std::invalid_argument(
                "Number of classes must be greater than zero"
            );
        }

        std::vector<std::vector<std::size_t>> matrix(
            number_of_classes,
            std::vector<std::size_t>(number_of_classes, 0)
        );

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const Tensor logits = network.forward(inputs[i]);

            if (logits.size() != number_of_classes) {
                throw std::invalid_argument(
                    "Network output size does not match number of classes"
                );
            }

            const std::size_t predicted_class =
                get_predicted_class(logits);

            const std::size_t actual_class =
                get_target_class(targets[i], number_of_classes);

            ++matrix[actual_class][predicted_class];
        }

        return matrix;
    }

private:
    static void validate_dataset(
        const Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets
    ) {
        if (network.size() == 0) {
            throw std::logic_error(
                "Cannot evaluate an empty network"
            );
        }

        if (inputs.empty()) {
            throw std::invalid_argument(
                "Evaluation dataset cannot be empty"
            );
        }

        if (inputs.size() != targets.size()) {
            throw std::invalid_argument(
                "Inputs and targets must have the same size"
            );
        }
    }

    static std::size_t get_predicted_class(
        const Tensor& logits
    ) {
        const auto& shape = logits.shape();

        const bool valid_shape =
            (shape.size() == 1 && shape[0] > 0) ||
            (shape.size() == 2 &&
             shape[0] == 1 &&
             shape[1] > 0);

        if (!valid_shape) {
            throw std::invalid_argument(
                "Classification output must have shape [classes] or [1, classes]"
            );
        }

        if (logits.size() == 0) {
            throw std::invalid_argument(
                "Network output cannot be empty"
            );
        }

        const auto& values = logits.data();

        for (float value : values) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Network output must contain finite values"
                );
            }
        }

        return static_cast<std::size_t>(
            std::distance(
                values.begin(),
                std::max_element(values.begin(), values.end())
            )
        );
    }

    static std::size_t get_target_class(
        const Tensor& target,
        std::size_t number_of_classes
    ) {
        const auto& shape = target.shape();

        const bool valid_shape =
            (shape.size() == 1 &&
             shape[0] == number_of_classes) ||
            (shape.size() == 2 &&
             shape[0] == 1 &&
             shape[1] == number_of_classes);

        if (!valid_shape) {
            throw std::invalid_argument(
                "Target must be a one-hot vector with the expected number of classes"
            );
        }

        const auto& values = target.data();

        std::size_t selected_class = 0;
        std::size_t selected_count = 0;

        constexpr float tolerance = 1e-5f;

        for (std::size_t i = 0; i < values.size(); ++i) {
            const float value = values[i];

            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Target values must be finite"
                );
            }

            if (std::fabs(value - 1.0f) <= tolerance) {
                selected_class = i;
                ++selected_count;
            }
            else if (std::fabs(value) > tolerance) {
                throw std::invalid_argument(
                    "Target must use one-hot encoding"
                );
            }
        }

        if (selected_count != 1) {
            throw std::invalid_argument(
                "Target must contain exactly one active class"
            );
        }

        return selected_class;
    }
};
