//28-10-2026
//24-11-2026: volledig aangepast.
//25-11-2026: volledig aangepast
//7-12-2026: volledig aangepast


#pragma once

#include "LinearReLu.h"
#include "LinearLeakyReLU.h"
#include "LinearSigmoid.h"
#include "LinearTanh.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

// Bestaande numerieke waarden blijven behouden.
// Dit is belangrijk voor compatibiliteit met opgeslagen modellen.
enum class LayerType {
    Linear = 0,
    ReLU = 1,
    LeakyReLU = 2,
    Sigmoid = 3,
    Tanh = 4
};

struct LayerParameters {
    LayerType type;
    Tensor weights;
    Tensor bias;
    float negative_slope = 0.0f;
};

class Sequential {
public:
    void add(LinearReLU layer) {
        layers_.push_back(std::move(layer));
        forward_cache_valid_ = false;
    }

    void add(LinearLeakyReLU layer) {
        layers_.push_back(std::move(layer));
        forward_cache_valid_ = false;
    }

    void add(LinearSigmoid layer) {
        layers_.push_back(std::move(layer));
        forward_cache_valid_ = false;
    }

    void add(LinearTanh layer) {
        layers_.push_back(std::move(layer));
        forward_cache_valid_ = false;
    }

    void add(Linear layer) {
        layers_.push_back(std::move(layer));
        forward_cache_valid_ = false;
    }

    Tensor forward(const Tensor& input) const {
        // Een nieuwe forward-pass maakt de vorige cache ongeldig.
        forward_cache_valid_ = false;
        input_cache_.clear();

        Tensor output = input;

        for (const auto& layer : layers_) {
            input_cache_.push_back(output);

            output = std::visit(
                [&output](const auto& current_layer) {
                    return current_layer.forward(output);
                },
                layer
            );
        }

        // Alleen een volledig geslaagde forward-pass is geldig.
        forward_cache_valid_ = true;

        return output;
    }

    Tensor backward(
        const Tensor& output_gradients,
        bool accumulate = false
    ) {
        if (!forward_cache_valid_ ||
            input_cache_.size() != layers_.size()) {
            throw std::logic_error(
                "A successful forward pass must be called before backward"
            );
        }

        Tensor gradients = output_gradients;

        for (std::size_t i = layers_.size(); i-- > 0;) {
            gradients = std::visit(
                [&](auto& current_layer) -> Tensor {
                    using Type =
                        std::decay_t<decltype(current_layer)>;

                    if constexpr (
                        std::is_same_v<Type, Linear>
                    ) {
                        return current_layer.backward(
                            input_cache_[i],
                            gradients,
                            accumulate
                        );
                    }
                    else {
                        return current_layer.backward(
                            gradients,
                            accumulate
                        );
                    }
                },
                layers_[i]
            );
        }

        return gradients;
    }

    void zero_grad() {
        for (auto& layer : layers_) {
            std::visit(
                [](auto& current_layer) {
                    current_layer.zero_grad();
                },
                layer
            );
        }
    }

    void scale_gradients(float factor) {
        if (!std::isfinite(factor) || factor < 0.0f) {
            throw std::invalid_argument(
                "Gradient scale must be a non-negative finite number"
            );
        }

        for (auto& layer : layers_) {
            std::visit(
                [factor](auto& current_layer) {
                    current_layer.scale_gradients(factor);
                },
                layer
            );
        }
    }

        void update_parameters(float learning_rate) {
        if (!std::isfinite(learning_rate) ||
            learning_rate <= 0.0f) {
            throw std::invalid_argument(
                "Learning rate must be a positive finite number"
            );
        }

        // Fase 1: bereid alle parameterupdates voor.
        // Er worden nog geen bestaande parameters gewijzigd.
        std::vector<std::pair<Tensor, Tensor>> prepared_updates;
        prepared_updates.reserve(layers_.size());

        for (const auto& layer : layers_) {
            prepared_updates.push_back(
                std::visit(
                    [learning_rate](const auto& current_layer) {
                        return current_layer.prepare_parameter_update(
                            learning_rate
                        );
                    },
                    layer
                )
            );
        }

        // Fase 2: alle voorbereidingen zijn geslaagd.
        // We kunnen nu veilig alle updates toepassen.
        forward_cache_valid_ = false;

        for (std::size_t i = 0; i < layers_.size(); ++i) {
            std::visit(
                [&](auto& current_layer) {
                    current_layer.apply_parameter_update(
                        std::move(prepared_updates[i].first),
                        std::move(prepared_updates[i].second)
                    );
                },
                layers_[i]
            );
        }
    }
    const Tensor& weight_gradients(
        std::size_t layer_index
    ) const {
        if (layer_index >= layers_.size()) {
            throw std::out_of_range(
                "Layer index is out of range"
            );
        }

        return std::visit(
            [](const auto& current_layer) -> const Tensor& {
                return current_layer.weight_gradients();
            },
            layers_[layer_index]
        );
    }

    const Tensor& bias_gradients(
        std::size_t layer_index
    ) const {
        if (layer_index >= layers_.size()) {
            throw std::out_of_range(
                "Layer index is out of range"
            );
        }

        return std::visit(
            [](const auto& current_layer) -> const Tensor& {
                return current_layer.bias_gradients();
            },
            layers_[layer_index]
        );
    }

    const Tensor& linear_output(
        std::size_t layer_index
    ) const {
        if (layer_index >= layers_.size()) {
            throw std::out_of_range(
                "Layer index is out of range"
            );
        }

        return std::visit(
            [](const auto& current_layer) -> const Tensor& {
                using Type =
                    std::decay_t<decltype(current_layer)>;

                if constexpr (
                    std::is_same_v<Type, Linear>
                ) {
                    throw std::invalid_argument(
                        "Linear layer has no separate activation output"
                    );
                }
                else {
                    return current_layer.linear_output();
                }
            },
            layers_[layer_index]
        );
    }

    Tensor activation_output(
        std::size_t layer_index
    ) const {
        if (layer_index >= layers_.size()) {
            throw std::out_of_range(
                "Layer index is out of range"
            );
        }

        return std::visit(
            [](const auto& current_layer) -> Tensor {
                using Type =
                    std::decay_t<decltype(current_layer)>;

                if constexpr (
                    std::is_same_v<Type, Linear>
                ) {
                    throw std::invalid_argument(
                        "Linear layer has no separate activation function"
                    );
                }
                else {
                    return current_layer.activation_output();
                }
            },
            layers_[layer_index]
        );
    }

    const Tensor& weights(
        std::size_t layer_index
    ) const {
        if (layer_index >= layers_.size()) {
            throw std::out_of_range(
                "Layer index is out of range"
            );
        }

        return std::visit(
            [](const auto& current_layer) -> const Tensor& {
                return current_layer.weights();
            },
            layers_[layer_index]
        );
    }

    const Tensor& bias(
        std::size_t layer_index
    ) const {
        if (layer_index >= layers_.size()) {
            throw std::out_of_range(
                "Layer index is out of range"
            );
        }

        return std::visit(
            [](const auto& current_layer) -> const Tensor& {
                return current_layer.bias();
            },
            layers_[layer_index]
        );
    }

    std::size_t size() const {
        return layers_.size();
    }

    LayerType layer_type(
        std::size_t layer_index
    ) const {
        if (layer_index >= layers_.size()) {
            throw std::out_of_range(
                "Layer index is out of range"
            );
        }

        return std::visit(
            [](const auto& current_layer) -> LayerType {
                using Type =
                    std::decay_t<decltype(current_layer)>;

                if constexpr (
                    std::is_same_v<Type, Linear>
                ) {
                    return LayerType::Linear;
                }
                else if constexpr (
                    std::is_same_v<Type, LinearReLU>
                ) {
                    return LayerType::ReLU;
                }
                else if constexpr (
                    std::is_same_v<Type, LinearLeakyReLU>
                ) {
                    return LayerType::LeakyReLU;
                }
                else if constexpr (
                    std::is_same_v<Type, LinearSigmoid>
                ) {
                    return LayerType::Sigmoid;
                }
                else {
                    return LayerType::Tanh;
                }
            },
            layers_[layer_index]
        );
    }

    float negative_slope(
        std::size_t layer_index
    ) const {
        if (layer_index >= layers_.size()) {
            throw std::out_of_range(
                "Layer index is out of range"
            );
        }

        return std::visit(
            [](const auto& current_layer) -> float {
                using Type =
                    std::decay_t<decltype(current_layer)>;

                if constexpr (
                    std::is_same_v<Type, LinearLeakyReLU>
                ) {
                    return current_layer.negative_slope();
                }
                else {
                    return 0.0f;
                }
            },
            layers_[layer_index]
        );
    }

void set_parameters(
    const std::vector<LayerParameters>& parameters
) {
    // Controleer eerst het aantal lagen.
    if (parameters.size() != layers_.size()) {
        throw std::invalid_argument(
            "Checkpoint has an incorrect number of layers"
        );
    }

    // Fase 1: valideer alle lagen voordat we iets wijzigen.
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const LayerParameters& current = parameters[i];

        if (current.type != layer_type(i)) {
            throw std::invalid_argument(
                "Checkpoint layer type does not match network"
            );
        }

        if (current.weights.shape() != weights(i).shape()) {
            throw std::invalid_argument(
                "Checkpoint weights have incorrect shape"
            );
        }

        if (current.bias.shape() != bias(i).shape()) {
            throw std::invalid_argument(
                "Checkpoint bias has incorrect shape"
            );
        }

        for (float value : current.weights.data()) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Checkpoint weights contain non-finite values"
                );
            }
        }

        for (float value : current.bias.data()) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Checkpoint biases contain non-finite values"
                );
            }
        }

        if (current.type == LayerType::LeakyReLU) {
            if (!std::isfinite(current.negative_slope) ||
                current.negative_slope < 0.0f ||
                current.negative_slope != negative_slope(i)) {
                throw std::invalid_argument(
                    "Checkpoint negative slope does not match network"
                );
            }
        }
    }

    // Fase 2: bereid alle tensor-kopieën voor.
    // Als een kopie mislukt, is het netwerk nog onaangeraakt.
    std::vector<std::pair<Tensor, Tensor>> prepared;
    prepared.reserve(parameters.size());

    for (const LayerParameters& current : parameters) {
        prepared.emplace_back(
            current.weights,
            current.bias
        );
    }

    // Fase 3: vervang de parameters met de voorbereide tensors.
    forward_cache_valid_ = false;

    for (std::size_t i = 0; i < prepared.size(); ++i) {
        std::visit(
            [&prepared, i](auto& current_layer) {
                current_layer.set_parameters(
                    std::move(prepared[i].first),
                    std::move(prepared[i].second)
                );
            },
            layers_[i]
        );
    }
}



    void swap(Sequential& other) noexcept
    {
        layers_.swap(other.layers_);
        input_cache_.swap(other.input_cache_);

        const bool current_cache_valid = forward_cache_valid_;

        forward_cache_valid_ = other.forward_cache_valid_;
        other.forward_cache_valid_ = current_cache_valid;
    }

private:
    using LayerVariant = std::variant<
        LinearReLU,
        LinearLeakyReLU,
        LinearSigmoid,
        LinearTanh,
        Linear
    >;

    std::vector<LayerVariant> layers_;

    mutable std::vector<Tensor> input_cache_;
    mutable bool forward_cache_valid_ = false;
};
