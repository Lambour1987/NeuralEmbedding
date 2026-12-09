
//4-12-26


#pragma once

#include "Optimizer.h"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>
#include <string>

class GradientDescent : public Optimizer {
public:
    explicit GradientDescent(
        float learning_rate,
        float l2_lambda = 0.0f,
        float l1_lambda = 0.0f
    )
        : learning_rate_(learning_rate),
          l2_lambda_(l2_lambda),
          l1_lambda_(l1_lambda)
    {
        validate_learning_rate(learning_rate_);
        validate_regularization(l2_lambda_, "L2");
        validate_regularization(l1_lambda_, "L1");
    }

    void step(Sequential& network) override {
        if (network.size() == 0) {
            throw std::invalid_argument(
                "Cannot optimize an empty network"
            );
        }

        std::vector<LayerParameters> next_parameters;
        next_parameters.reserve(network.size());

        for (std::size_t i = 0; i < network.size(); ++i) {
            const Tensor& weights = network.weights(i);
            const Tensor& bias = network.bias(i);

            const Tensor& weight_gradients =
                network.weight_gradients(i);

            const Tensor& bias_gradients =
                network.bias_gradients(i);

            if (weights.shape() != weight_gradients.shape() ||
                bias.shape() != bias_gradients.shape()) {
                throw std::invalid_argument(
                    "Gradient shape does not match parameter shape"
                );
            }

            std::vector<float> updated_weights =
                weights.data();

            std::vector<float> updated_bias =
                bias.data();

            // Update weights inclusief L1 en L2.
            for (std::size_t j = 0; j < weights.size(); ++j) {
                const double weight = weights.data()[j];

                const double gradient =
                    weight_gradients.data()[j];

                const double l2_gradient =
                    static_cast<double>(l2_lambda_) * weight;

                const double l1_gradient =
                    static_cast<double>(l1_lambda_) *
                    (weight > 0.0 ? 1.0 :
                     weight < 0.0 ? -1.0 : 0.0);

                const double regularized_gradient =
                    gradient + l2_gradient + l1_gradient;

                const double updated_parameter =
                    weight -
                    static_cast<double>(learning_rate_) *
                    regularized_gradient;

                updated_weights[j] =
                    static_cast<float>(updated_parameter);

                if (!std::isfinite(updated_weights[j])) {
                    throw std::overflow_error(
                        "Gradient Descent produced a non-finite weight"
                    );
                }
            }

            // Biases worden niet geregulariseerd.
            for (std::size_t j = 0; j < bias.size(); ++j) {
                const double updated_parameter =
                    static_cast<double>(bias.data()[j]) -
                    static_cast<double>(learning_rate_) *
                    bias_gradients.data()[j];

                updated_bias[j] =
                    static_cast<float>(updated_parameter);

                if (!std::isfinite(updated_bias[j])) {
                    throw std::overflow_error(
                        "Gradient Descent produced a non-finite bias"
                    );
                }
            }

            next_parameters.push_back({
                network.layer_type(i),
                Tensor(
                    std::move(updated_weights),
                    weights.shape()
                ),
                Tensor(
                    std::move(updated_bias),
                    bias.shape()
                ),
                network.negative_slope(i)
            });
        }

        // Pas parameters pas toe als alle updates geldig zijn.
        network.set_parameters(next_parameters);
    }

    float learning_rate() const override {
        return learning_rate_;
    }

    void set_learning_rate(float learning_rate) override {
        validate_learning_rate(learning_rate);
        learning_rate_ = learning_rate;
    }

    float l2_lambda() const {
        return l2_lambda_;
    }

    void set_l2_lambda(float l2_lambda) {
        validate_regularization(l2_lambda, "L2");
        l2_lambda_ = l2_lambda;
    }

    float l1_lambda() const {
        return l1_lambda_;
    }

    void set_l1_lambda(float l1_lambda) {
        validate_regularization(l1_lambda, "L1");
        l1_lambda_ = l1_lambda;
    }

    OptimizerType type() const override {
    return OptimizerType::GradientDescent;
}

private:
    float learning_rate_;
    float l2_lambda_;
    float l1_lambda_;

    static void validate_learning_rate(float value) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::invalid_argument(
                "Learning rate must be a positive finite number"
            );
        }
    }

    static void validate_regularization(
        float value,
        const char* name
    ) {
        if (!std::isfinite(value) || value < 0.0f) {
            throw std::invalid_argument(
                std::string(name) +
                " lambda must be a non-negative finite number"
            );
        }
    }
};
