//27-10-2026


#pragma once

#include "TensorOps.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

//24-11-26
#include <optional>
#include <utility>
#include <cmath>
#include <type_traits>

class Linear {
public:
    Linear(Tensor weights, Tensor bias)
        : weights_(std::move(weights)),
          bias_(std::move(bias))
    {
        if (weights_.shape().size() != 2) {
            throw std::invalid_argument(
                "Linear weights must be a 2D tensor"
            );
        }

        if (bias_.shape().size() != 1) {
            throw std::invalid_argument(
                "Linear bias must be a 1D tensor"
            );
        }

        if (weights_.shape()[1] != bias_.shape()[0]) {
            throw std::invalid_argument(
                "Bias size must match output features"
            );
        }
    }

    Tensor forward(const Tensor& input) const
    {
        if (input.shape().size() != 2) {
            throw std::invalid_argument(
                "Linear input must be a 2D tensor"
            );
        }

        if (input.shape()[1] != weights_.shape()[0]) {
            throw std::invalid_argument(
                "Input features do not match weights"
            );
        }

        const std::size_t batch_size = input.shape()[0];
        const std::size_t output_features = weights_.shape()[1];

        Tensor output = matmul(input, weights_);
        std::vector<float> result = output.data();

        for (std::size_t row = 0; row < batch_size; ++row) {
            for (std::size_t col = 0;
                 col < output_features;
                 ++col) {
                result[row * output_features + col] +=
                    bias_.data()[col];
            }
        }

        return Tensor(
            std::move(result),
            {batch_size, output_features}
        );
    }

    const Tensor& weights() const
    {
        return weights_;
    }

    const Tensor& bias() const
    {
        return bias_;
    }
    //27-11-2026:
    //8-12-2026

    // Strong exception-safe parameter replacement.
    void set_parameters(
        const Tensor& new_weights,
        const Tensor& new_bias
    ) {
        validate_parameters(new_weights, new_bias);

        // Prepare both copies before modifying current parameters.
        Tensor next_weights = new_weights;
        Tensor next_bias = new_bias;

        set_parameters(
            std::move(next_weights),
            std::move(next_bias)
        );
    }

    void set_parameters(
        Tensor&& new_weights,
        Tensor&& new_bias
    ) {
        validate_parameters(new_weights, new_bias);

        weights_ = std::move(new_weights);
        bias_ = std::move(new_bias);

        weight_gradients_.reset();
        bias_gradients_.reset();
    }


    //24-11-2026: Uitbreiding Backward
    //25-11-2026: Weer uitbreiding
    Tensor backward(
    const Tensor& input,
    const Tensor& output_gradients,
    bool accumulate = false
    );

    const Tensor& weight_gradients() const;

    const Tensor& bias_gradients() const;

    std::pair<Tensor, Tensor> prepare_parameter_update(
    float learning_rate
    ) const;

    void apply_parameter_update(
        Tensor&& new_weights,
        Tensor&& new_bias
    ) noexcept;

    void update_parameters(float learning_rate);

    void zero_grad();

    void scale_gradients(float factor);

    static_assert(std::is_nothrow_move_assignable_v<Tensor>,
    "Tensor must be nothrow move assignable");

private:
    void validate_parameters(
        const Tensor& new_weights,
        const Tensor& new_bias
    ) const {
        if (new_weights.shape() != weights_.shape()) {
            throw std::invalid_argument(
                "New weights have incorrect shape"
            );
        }

        if (new_bias.shape() != bias_.shape()) {
            throw std::invalid_argument(
                "New bias has incorrect shape"
            );
        }

        for (float value : new_weights.data()) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Weights must contain finite values"
                );
            }
        }

        for (float value : new_bias.data()) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Bias must contain finite values"
                );
            }
        }
    }
    Tensor weights_;
    Tensor bias_;

    //24-11-2026: Nieuw
    std::optional<Tensor> weight_gradients_;
    std::optional<Tensor> bias_gradients_;
};




//24-11-26: onderstaande hier toevoegen? buiten de class


inline Tensor Linear::backward(
    const Tensor& input,
    const Tensor& output_gradients,
    bool accumulate
)
{
    if (input.shape().size() != 2 ||
        input.shape()[1] != weights_.shape()[0]) {
        throw std::invalid_argument(
            "Backward input shape does not match weights"
        );
    }

    if (output_gradients.shape().size() != 2 ||
        output_gradients.shape()[0] != input.shape()[0] ||
        output_gradients.shape()[1] != weights_.shape()[1]) {
        throw std::invalid_argument(
            "Output gradients have incorrect shape"
        );
    }

    if (input.shape()[0] == 0) {
        throw std::invalid_argument(
            "Backward requires a non-empty batch"
        );
    }

    Tensor new_weight_gradients = matmul(
        transpose(input),
        output_gradients
    );

    const std::size_t batch_size = input.shape()[0];
    const std::size_t output_features = weights_.shape()[1];

    std::vector<float> bias_gradient(output_features, 0.0f);

    for (std::size_t row = 0; row < batch_size; ++row) {
        for (std::size_t col = 0; col < output_features; ++col) {
            bias_gradient[col] +=
                output_gradients.data()[row * output_features + col];
        }
    }

    Tensor new_bias_gradients(
        std::move(bias_gradient),
        {output_features}
    );

    Tensor new_input_gradients = matmul(
        output_gradients,
        transpose(weights_)
    );

    if (accumulate &&
        weight_gradients_.has_value() &&
        bias_gradients_.has_value()) {

        std::vector<float> accumulated_weights =
            weight_gradients_->data();

        std::vector<float> accumulated_bias =
            bias_gradients_->data();

        for (std::size_t i = 0; i < accumulated_weights.size(); ++i) {
            accumulated_weights[i] +=
                new_weight_gradients.data()[i];
        }

        for (std::size_t i = 0; i < accumulated_bias.size(); ++i) {
            accumulated_bias[i] +=
                new_bias_gradients.data()[i];
        }

        Tensor next_weight_gradients(
            std::move(accumulated_weights),
            weights_.shape()
        );

        Tensor next_bias_gradients(
            std::move(accumulated_bias),
            bias_.shape()
         );

        weight_gradients_ = std::move(next_weight_gradients);
        bias_gradients_ = std::move(next_bias_gradients);
    }
    else {
        weight_gradients_ = std::move(new_weight_gradients);
        bias_gradients_ = std::move(new_bias_gradients);
    }

    return new_input_gradients;
}


inline void Linear::zero_grad()
{
    weight_gradients_ = Tensor(
        std::vector<float>(weights_.size(), 0.0f),
        weights_.shape()
    );

    bias_gradients_ = Tensor(
        std::vector<float>(bias_.size(), 0.0f),
        bias_.shape()
    );
}
inline void Linear::scale_gradients(float factor)
{
    if (!std::isfinite(factor) || factor < 0.0f) {
        throw std::invalid_argument(
            "Gradient scale must be a non-negative finite number"
        );
    }

    const Tensor& weight_gradient = weight_gradients();
    const Tensor& bias_gradient = bias_gradients();

    std::vector<float> scaled_weights = weight_gradient.data();
    std::vector<float> scaled_bias = bias_gradient.data();

    for (float& value : scaled_weights) {
        value *= factor;
    }

    for (float& value : scaled_bias) {
        value *= factor;
    }

    weight_gradients_ = Tensor(
        std::move(scaled_weights),
        weights_.shape()
    );

    bias_gradients_ = Tensor(
        std::move(scaled_bias),
        bias_.shape()
    );
}


inline const Tensor& Linear::weight_gradients() const
{
    if (!weight_gradients_.has_value()) {
        throw std::logic_error(
            "Weight gradients have not been calculated"
        );
    }

    return weight_gradients_.value();
}

inline const Tensor& Linear::bias_gradients() const
{
    if (!bias_gradients_.has_value()) {
        throw std::logic_error(
            "Bias gradients have not been calculated"
        );
    }

    return bias_gradients_.value();
}

inline std::pair<Tensor, Tensor>
Linear::prepare_parameter_update(float learning_rate) const
{
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0f) {
        throw std::invalid_argument(
            "Learning rate must be a positive finite number"
        );
    }

    const Tensor& weight_gradient = weight_gradients();
    const Tensor& bias_gradient = bias_gradients();

    if (weight_gradient.shape() != weights_.shape() ||
        bias_gradient.shape() != bias_.shape()) {
        throw std::logic_error(
            "Gradient shapes do not match parameter shapes"
        );
    }

    std::vector<float> updated_weights = weights_.data();

    for (std::size_t i = 0; i < updated_weights.size(); ++i) {
        updated_weights[i] -=
            learning_rate * weight_gradient.data()[i];

        if (!std::isfinite(updated_weights[i])) {
            throw std::overflow_error(
                "Updated weights contain non-finite values"
            );
        }
    }

    std::vector<float> updated_bias = bias_.data();

    for (std::size_t i = 0; i < updated_bias.size(); ++i) {
        updated_bias[i] -=
            learning_rate * bias_gradient.data()[i];

        if (!std::isfinite(updated_bias[i])) {
            throw std::overflow_error(
                "Updated biases contain non-finite values"
            );
        }
    }

    Tensor new_weights(
        std::move(updated_weights),
        weights_.shape()
    );

    Tensor new_bias(
        std::move(updated_bias),
        bias_.shape()
    );

    return {
        std::move(new_weights),
        std::move(new_bias)
    };
}

inline void Linear::apply_parameter_update(
    Tensor&& new_weights,
    Tensor&& new_bias
) noexcept
{
    weights_ = std::move(new_weights);
    bias_ = std::move(new_bias);
}

inline void Linear::update_parameters(float learning_rate)
{
    auto prepared = prepare_parameter_update(learning_rate);

    apply_parameter_update(
        std::move(prepared.first),
        std::move(prepared.second)
    );
}