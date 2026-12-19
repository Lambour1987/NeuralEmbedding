//1-12-2026


#pragma once

#include "Linear.h"
#include "Activations.h"

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

class LinearTanh {
public:
    LinearTanh(Tensor weights, Tensor bias)
        : linear_(std::move(weights), std::move(bias)) {
    }

        Tensor forward(const Tensor& input) const {
        Tensor next_input_cache = input;

        Tensor next_linear_output = linear_.forward(input);

        Tensor next_activation_output = tanh_activation(
            next_linear_output
        );

        input_cache_ = std::move(next_input_cache);
        linear_output_cache_ = std::move(next_linear_output);
        activation_output_cache_ = std::move(next_activation_output);

        return activation_output_cache_.value();
    }

    const Tensor& activation_output() const {
        if (!activation_output_cache_.has_value()) {
            throw std::logic_error(
                "Forward must be called before accessing activation output"
            );
        }

        return activation_output_cache_.value();
    }

    Tensor backward(
        const Tensor& output_gradients,
        bool accumulate = false
    ) {
        if (!input_cache_.has_value() ||
            !activation_output_cache_.has_value()) {
            throw std::logic_error(
                "Forward must be called before backward"
            );
        }

        const Tensor& activation =
            activation_output_cache_.value();

        if (output_gradients.shape() != activation.shape()) {
            throw std::invalid_argument(
                "Output gradients have incorrect shape"
            );
        }

        std::vector<float> gradients =
            output_gradients.data();

        for (std::size_t i = 0; i < gradients.size(); ++i) {
            const float value = activation.data()[i];

            gradients[i] *= 1.0f - value * value;
        }

        Tensor linear_gradients(
            std::move(gradients),
            activation.shape()
        );

        return linear_.backward(
            input_cache_.value(),
            linear_gradients,
            accumulate
        );
    }

    const Tensor& weight_gradients() const {
        return linear_.weight_gradients();
    }

    const Tensor& bias_gradients() const {
        return linear_.bias_gradients();
    }

    const Tensor& weights() const {
        return linear_.weights();
    }

    const Tensor& bias() const {
        return linear_.bias();
    }

    void set_parameters(
    const Tensor& new_weights,
    const Tensor& new_bias
    ) {
        linear_.set_parameters(new_weights, new_bias);

        input_cache_.reset();
        linear_output_cache_.reset();
        activation_output_cache_.reset();
    }

    void zero_grad() {
        linear_.zero_grad();
    }

    void scale_gradients(float factor) {
        linear_.scale_gradients(factor);
    }

        std::pair<Tensor, Tensor> prepare_parameter_update(
        float learning_rate
    ) const {
        return linear_.prepare_parameter_update(learning_rate);
    }

    void apply_parameter_update(
        Tensor&& new_weights,
        Tensor&& new_bias
    ) noexcept {
        linear_.apply_parameter_update(
            std::move(new_weights),
            std::move(new_bias)
        );

        input_cache_.reset();
        linear_output_cache_.reset();
        activation_output_cache_.reset();
    }

    void update_parameters(float learning_rate) {
        auto prepared = prepare_parameter_update(learning_rate);

        apply_parameter_update(
            std::move(prepared.first),
            std::move(prepared.second)
        );
    }


    const Tensor& linear_output() const {
    if (!linear_output_cache_.has_value()) {
        throw std::logic_error(
            "Forward must be called before accessing linear output"
        );
    }

    return linear_output_cache_.value();
}

void set_parameters(
    Tensor&& new_weights,
    Tensor&& new_bias
) {
    linear_.set_parameters(
        std::move(new_weights),
        std::move(new_bias)
    );

    input_cache_.reset();
    linear_output_cache_.reset();
    activation_output_cache_.reset();
}

private:
    Linear linear_;

    mutable std::optional<Tensor> input_cache_;
    mutable std::optional<Tensor> activation_output_cache_;
    mutable std::optional<Tensor> linear_output_cache_;
};
