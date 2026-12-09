//30-11-2026


#pragma once

#include "Optimizer.h"
#include "OptimizerState.h"

#include <cstdint>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

class Momentum : public Optimizer {
public:
    explicit Momentum(
        float learning_rate,
        float momentum = 0.9f
    )
        : learning_rate_(learning_rate),
          momentum_(momentum)
    {
        validate_learning_rate(learning_rate_);
        validate_momentum(momentum_);
    }

    void step(Sequential& network) override {
    if (network.size() == 0) {
        throw std::invalid_argument(
            "Cannot optimize an empty network"
        );
    }

    if (initialized_) {
        validate_network(network);
    }

    // Bereid netwerkmetadata voor voordat parameters wijzigen.
    std::vector<LayerType> next_layer_types;
    std::vector<float> next_negative_slopes;

    if (!initialized_) {
        next_layer_types.reserve(network.size());
        next_negative_slopes.reserve(network.size());

        for (std::size_t i = 0; i < network.size(); ++i) {
            next_layer_types.push_back(network.layer_type(i));
            next_negative_slopes.push_back(
                network.negative_slope(i)
            );
        }
    }

    // Hierna volgen je bestaande berekeningen...

        std::vector<Tensor> next_weight_velocity;
        std::vector<Tensor> next_bias_velocity;
        std::vector<LayerParameters> next_parameters;

        next_weight_velocity.reserve(network.size());
        next_bias_velocity.reserve(network.size());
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

            std::vector<float> weight_velocity;
            std::vector<float> bias_velocity;

            std::vector<float> updated_weights;
            std::vector<float> updated_bias;

            weight_velocity.reserve(weights.size());
            bias_velocity.reserve(bias.size());

            updated_weights.reserve(weights.size());
            updated_bias.reserve(bias.size());

            for (std::size_t j = 0; j < weights.size(); ++j) {
                const float previous_velocity =
                    initialized_
                    ? weight_velocity_[i].data()[j]
                    : 0.0f;

                const float gradient =
                    weight_gradients.data()[j];

                const float velocity =
                    momentum_ * previous_velocity + gradient;

                const float parameter =
                    weights.data()[j] -
                    learning_rate_ * velocity;

                if (!std::isfinite(velocity) ||
                    !std::isfinite(parameter)) {
                    throw std::overflow_error(
                        "Momentum produced a non-finite weight"
                    );
                }

                weight_velocity.push_back(velocity);
                updated_weights.push_back(parameter);
            }

            for (std::size_t j = 0; j < bias.size(); ++j) {
                const float previous_velocity =
                    initialized_
                    ? bias_velocity_[i].data()[j]
                    : 0.0f;

                const float gradient =
                    bias_gradients.data()[j];

                const float velocity =
                    momentum_ * previous_velocity + gradient;

                const float parameter =
                    bias.data()[j] -
                    learning_rate_ * velocity;

                if (!std::isfinite(velocity) ||
                    !std::isfinite(parameter)) {
                    throw std::overflow_error(
                        "Momentum produced a non-finite bias"
                    );
                }

                bias_velocity.push_back(velocity);
                updated_bias.push_back(parameter);
            }

            next_weight_velocity.emplace_back(
                std::move(weight_velocity),
                weights.shape()
            );

            next_bias_velocity.emplace_back(
                std::move(bias_velocity),
                bias.shape()
            );

            next_parameters.push_back({
                network.layer_type(i),
                Tensor(std::move(updated_weights), weights.shape()),
                Tensor(std::move(updated_bias), bias.shape()),
                network.negative_slope(i)
            });
        }

        // Pas eerst het netwerk aan.
        network.set_parameters(next_parameters);

        // Bewaar daarna de nieuwe optimizerstatus.
        weight_velocity_ = std::move(next_weight_velocity);
        bias_velocity_ = std::move(next_bias_velocity);

        if (!initialized_) {
            layer_types_ = std::move(next_layer_types);
            negative_slopes_ = std::move(next_negative_slopes);
            initialized_ = true;
        }
    }

    float learning_rate() const override {
        return learning_rate_;
    }

    void set_learning_rate(float learning_rate) override {
        validate_learning_rate(learning_rate);
        learning_rate_ = learning_rate;
    }

    float momentum() const {
        return momentum_;
    }

    void set_momentum(float momentum) {
        validate_momentum(momentum);
        momentum_ = momentum;
    }
    MomentumState get_state() const {
    MomentumState state;

    state.initialized = initialized_;

    state.network_metadata.layer_types = layer_types_;
    state.network_metadata.negative_slopes = negative_slopes_;

    state.weight_velocity = weight_velocity_;
    state.bias_velocity = bias_velocity_;

    return state;
}

    void set_state(const MomentumState& state) {
        validate_state(state);

        // Maak eerst volledige kopieën.
        // Als een kopie mislukt, blijft de huidige status intact.
        auto next_weight_velocity = state.weight_velocity;
        auto next_bias_velocity = state.bias_velocity;

        auto next_layer_types =
            state.network_metadata.layer_types;

        auto next_negative_slopes =
            state.network_metadata.negative_slopes;

        // Pas de status pas toe nadat alle kopieën gelukt zijn.
        weight_velocity_ = std::move(next_weight_velocity);
        bias_velocity_ = std::move(next_bias_velocity);

        layer_types_ = std::move(next_layer_types);
        negative_slopes_ = std::move(next_negative_slopes);

        initialized_ = state.initialized;
    }

    void reset() {
        weight_velocity_.clear();
        bias_velocity_.clear();
        layer_types_.clear();
        negative_slopes_.clear();
        initialized_ = false;
    }

    OptimizerType type() const override {
    return OptimizerType::Momentum;
}

private:
    float learning_rate_;
    float momentum_;

    std::vector<Tensor> weight_velocity_;
    std::vector<Tensor> bias_velocity_;

    std::vector<LayerType> layer_types_;
    std::vector<float> negative_slopes_;

    bool initialized_ = false;

    static void validate_learning_rate(float value) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::invalid_argument(
                "Learning rate must be a positive finite number"
            );
        }
    }

    static void validate_momentum(float value) {
        if (!std::isfinite(value) ||
            value < 0.0f ||
            value >= 1.0f) {
            throw std::invalid_argument(
                "Momentum must be finite and in the range [0, 1)"
            );
        }
    }

    void validate_network(const Sequential& network) const {
        if (network.size() != weight_velocity_.size() ||
            network.size() != bias_velocity_.size() ||
            network.size() != layer_types_.size() ||
            network.size() != negative_slopes_.size()) {
            throw std::invalid_argument(
                "Network structure changed after Momentum initialization"
            );
}

        for (std::size_t i = 0; i < network.size(); ++i) {
            if (network.layer_type(i) != layer_types_[i] ||
                network.negative_slope(i) != negative_slopes_[i] ||
                network.weights(i).shape() !=
                    weight_velocity_[i].shape() ||
                network.bias(i).shape() !=
                    bias_velocity_[i].shape()) {
                throw std::invalid_argument(
                    "Network structure changed after Momentum initialization"
                );
            }
        }

    }
        static void validate_state(const MomentumState& state) {
        const auto& metadata = state.network_metadata;

        if (!state.initialized) {
            if (!metadata.layer_types.empty() ||
                !metadata.negative_slopes.empty() ||
                !state.weight_velocity.empty() ||
                !state.bias_velocity.empty()) {
                throw std::invalid_argument(
                    "Uninitialized Momentum state contains data"
                );
            }

            return;
        }

        const std::size_t layer_count =
            metadata.layer_types.size();

        if (layer_count == 0 ||
            metadata.negative_slopes.size() != layer_count ||
            state.weight_velocity.size() != layer_count ||
            state.bias_velocity.size() != layer_count) {
            throw std::invalid_argument(
                "Momentum state contains inconsistent layer counts"
            );
        }

        for (std::size_t i = 0; i < layer_count; ++i) {
            const auto layer_type =
                static_cast<std::uint8_t>(metadata.layer_types[i]);

            if (layer_type >
                static_cast<std::uint8_t>(LayerType::Tanh)) {
                throw std::invalid_argument(
                    "Momentum state contains an invalid layer type"
                );
            }

            if (!std::isfinite(metadata.negative_slopes[i])) {
                throw std::invalid_argument(
                    "Momentum state contains a non-finite negative slope"
                );
            }

            validate_velocity_tensor(state.weight_velocity[i]);
            validate_velocity_tensor(state.bias_velocity[i]);
        }
    }

    static void validate_velocity_tensor(const Tensor& tensor) {
        for (float value : tensor.data()) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Momentum state contains a non-finite velocity"
                );
            }
        }
    }
};