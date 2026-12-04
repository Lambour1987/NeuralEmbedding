//30-11-2026


#pragma once

#include "Optimizer.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

class Adam : public Optimizer {
public:
    explicit Adam(
        float learning_rate = 0.001f,
        float beta1 = 0.9f,
        float beta2 = 0.999f,
        float epsilon = 1e-8f,
        float weight_decay = 0.0f
    )
        : learning_rate_(learning_rate),
            beta1_(beta1),
            beta2_(beta2),
            epsilon_(epsilon),
            weight_decay_(weight_decay)
    {
        validate_learning_rate(learning_rate_);
        validate_beta(beta1_);
        validate_beta(beta2_);
        validate_epsilon(epsilon_);
        validate_weight_decay(weight_decay_);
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

        if (time_step_ ==
            std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error(
                "Adam time step exceeded its supported limit"
            );
        }

        const std::uint64_t next_time_step = time_step_ + 1;

        const double correction1 =
            1.0 - std::pow(
                static_cast<double>(beta1_),
                static_cast<double>(next_time_step)
            );

        const double correction2 =
            1.0 - std::pow(
                static_cast<double>(beta2_),
                static_cast<double>(next_time_step)
            );

        std::vector<Tensor> next_weight_m;
        std::vector<Tensor> next_weight_v;
        std::vector<Tensor> next_bias_m;
        std::vector<Tensor> next_bias_v;

        std::vector<LayerParameters> next_parameters;

        next_weight_m.reserve(network.size());
        next_weight_v.reserve(network.size());
        next_bias_m.reserve(network.size());
        next_bias_v.reserve(network.size());
        next_parameters.reserve(network.size());

        std::vector<LayerType> next_layer_types;
        std::vector<float> next_negative_slopes;

        if (!initialized_) {
            next_layer_types.reserve(network.size());
            next_negative_slopes.reserve(network.size());
        }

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

            std::vector<float> weight_m;
            std::vector<float> weight_v;
            std::vector<float> bias_m;
            std::vector<float> bias_v;

            std::vector<float> updated_weights;
            std::vector<float> updated_bias;

            weight_m.reserve(weights.size());
            weight_v.reserve(weights.size());
            updated_weights.reserve(weights.size());

            bias_m.reserve(bias.size());
            bias_v.reserve(bias.size());
            updated_bias.reserve(bias.size());

            // Update weights.
            for (std::size_t j = 0; j < weights.size(); ++j) {
                const float gradient =
                    weight_gradients.data()[j];

                const float previous_m =
                    initialized_ ? weight_m_[i].data()[j] : 0.0f;

                const float previous_v =
                    initialized_ ? weight_v_[i].data()[j] : 0.0f;

                const float m =
                    beta1_ * previous_m +
                    (1.0f - beta1_) * gradient;

                const float v =
                    beta2_ * previous_v +
                    (1.0f - beta2_) * gradient * gradient;

                const double corrected_m =
                    static_cast<double>(m) / correction1;

                const double corrected_v =
                    static_cast<double>(v) / correction2;

                const double update =
                    static_cast<double>(learning_rate_) *
                    corrected_m /
                    (std::sqrt(corrected_v) + epsilon_);

                const double weight =
                    static_cast<double>(weights.data()[j]);

                const double decay =
                    static_cast<double>(learning_rate_) *
                    static_cast<double>(weight_decay_) *
                    weight;

                const float parameter =
                    static_cast<float>(
                        weight - update - decay
                    );

                if (!std::isfinite(m) ||
                    !std::isfinite(v) ||
                    !std::isfinite(parameter)) {
                    throw std::overflow_error(
                        "Adam produced a non-finite weight"
                    );
                }

                weight_m.push_back(m);
                weight_v.push_back(v);
                updated_weights.push_back(parameter);
            }

            // Update biases.
            for (std::size_t j = 0; j < bias.size(); ++j) {
                const float gradient =
                    bias_gradients.data()[j];

                const float previous_m =
                    initialized_ ? bias_m_[i].data()[j] : 0.0f;

                const float previous_v =
                    initialized_ ? bias_v_[i].data()[j] : 0.0f;

                const float m =
                    beta1_ * previous_m +
                    (1.0f - beta1_) * gradient;

                const float v =
                    beta2_ * previous_v +
                    (1.0f - beta2_) * gradient * gradient;

                const double corrected_m =
                    static_cast<double>(m) / correction1;

                const double corrected_v =
                    static_cast<double>(v) / correction2;

                const double update =
                    static_cast<double>(learning_rate_) *
                    corrected_m /
                    (std::sqrt(corrected_v) + epsilon_);

                const float parameter =
                    static_cast<float>(
                        static_cast<double>(bias.data()[j]) -
                        update
                    );

                if (!std::isfinite(m) ||
                    !std::isfinite(v) ||
                    !std::isfinite(parameter)) {
                    throw std::overflow_error(
                        "Adam produced a non-finite bias"
                    );
                }

                bias_m.push_back(m);
                bias_v.push_back(v);
                updated_bias.push_back(parameter);
            }

            next_weight_m.emplace_back(
                std::move(weight_m), weights.shape()
            );

            next_weight_v.emplace_back(
                std::move(weight_v), weights.shape()
            );

            next_bias_m.emplace_back(
                std::move(bias_m), bias.shape()
            );

            next_bias_v.emplace_back(
                std::move(bias_v), bias.shape()
            );

            next_parameters.push_back({
                network.layer_type(i),
                Tensor(std::move(updated_weights), weights.shape()),
                Tensor(std::move(updated_bias), bias.shape()),
                network.negative_slope(i)
            });

            if (!initialized_) {
                next_layer_types.push_back(network.layer_type(i));
                next_negative_slopes.push_back(
                    network.negative_slope(i)
                );
            }
        }

        // Pas eerst het netwerk aan.
        network.set_parameters(next_parameters);

        // Bewaar daarna de nieuwe Adam-toestand.
        weight_m_ = std::move(next_weight_m);
        weight_v_ = std::move(next_weight_v);
        bias_m_ = std::move(next_bias_m);
        bias_v_ = std::move(next_bias_v);

        time_step_ = next_time_step;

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

    float beta1() const {
        return beta1_;
    }

    void set_beta1(float beta1) {
        validate_beta(beta1);
        beta1_ = beta1;
    }

    float beta2() const {
        return beta2_;
    }

    void set_beta2(float beta2) {
        validate_beta(beta2);
        beta2_ = beta2;
    }

    float epsilon() const {
        return epsilon_;
    }

    void set_epsilon(float epsilon) {
        validate_epsilon(epsilon);
        epsilon_ = epsilon;
    }

    std::uint64_t time_step() const {
        return time_step_;
    }

    void reset() {
        weight_m_.clear();
        weight_v_.clear();
        bias_m_.clear();
        bias_v_.clear();

        layer_types_.clear();
        negative_slopes_.clear();

        time_step_ = 0;
        initialized_ = false;
    }
    float weight_decay() const {
        return weight_decay_;
    }

    void set_weight_decay(float weight_decay) {
        validate_weight_decay(weight_decay);
        weight_decay_ = weight_decay;
    }   

private:
    float learning_rate_;
    float beta1_;
    float beta2_;
    float epsilon_;
    float weight_decay_;

    std::uint64_t time_step_ = 0;

    std::vector<Tensor> weight_m_;
    std::vector<Tensor> weight_v_;

    std::vector<Tensor> bias_m_;
    std::vector<Tensor> bias_v_;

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

    static void validate_beta(float value) {
        if (!std::isfinite(value) ||
            value < 0.0f ||
            value >= 1.0f) {
            throw std::invalid_argument(
                "Beta must be finite and in the range [0, 1)"
            );
        }
    }

    static void validate_epsilon(float value) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::invalid_argument(
                "Epsilon must be a positive finite number"
            );
        }
    }

    void validate_network(const Sequential& network) const {
        if (network.size() != weight_m_.size() ||
            network.size() != weight_v_.size() ||
            network.size() != bias_m_.size() ||
            network.size() != bias_v_.size() ||
            network.size() != layer_types_.size()) {
            throw std::invalid_argument(
                "Network structure changed after Adam initialization"
            );
        }

        for (std::size_t i = 0; i < network.size(); ++i) {
            if (network.layer_type(i) != layer_types_[i] ||
                network.negative_slope(i) != negative_slopes_[i] ||
                network.weights(i).shape() != weight_m_[i].shape() ||
                network.bias(i).shape() != bias_m_[i].shape()) {
                throw std::invalid_argument(
                    "Network structure changed after Adam initialization"
                );
            }
        }
    }

    static void validate_weight_decay(float value) {
        if (!std::isfinite(value) || value < 0.0f) {
            throw std::invalid_argument(
                "Weight decay must be a non-negative finite number"
            );
        }
    }
};
