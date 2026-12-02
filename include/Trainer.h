
#pragma once

#include "Activations.h"
#include "GradientDescent.h"
#include "Loss.h"
#include "Sequential.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

using EpochCallback = std::function<void(
    std::size_t,
    const Sequential&,
    float
)>;

class Trainer {
public:

    // ==================================================
    // REGRESSION: bestaande MSE-training
    // ==================================================

    // Voert één volledige MSE-trainingsstap uit.
    float train_step(
        Sequential& network,
        Optimizer& optimizer,
        const Tensor& input,
        const Tensor& target
    ) const {
        if (network.size() == 0) {
            throw std::logic_error(
                "Cannot train an empty network"
            );
        }

        Tensor predictions = network.forward(input);

        const float loss =
            mean_squared_error(predictions, target);

        Tensor loss_gradients =
            mean_squared_error_backward(predictions, target);

        network.backward(loss_gradients);

        optimizer.step(network);

        return loss;
    }

    // MSE-training met online gradient descent.
    std::vector<float> train(
        Sequential& network,
        Optimizer& optimizer,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets,
        std::size_t epochs,
        EpochCallback callback = {},
        std::size_t start_epoch = 0
    ) const {
        if (inputs.empty()) {
            throw std::invalid_argument(
                "Training dataset cannot be empty"
            );
        }

        if (inputs.size() != targets.size()) {
            throw std::invalid_argument(
                "Inputs and targets must have the same size"
            );
        }

        if (epochs == 0) {
            throw std::invalid_argument(
                "Number of epochs must be greater than zero"
            );
        }

        std::vector<float> loss_history;
        loss_history.reserve(epochs);

        for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
            float total_loss = 0.0f;

            for (std::size_t i = 0; i < inputs.size(); ++i) {
                total_loss += train_step(
                    network,
                    optimizer,
                    inputs[i],
                    targets[i]
                );
            }

            const float average_loss =
                total_loss / static_cast<float>(inputs.size());

            loss_history.push_back(average_loss);

            if (callback) {
                callback(
                    start_epoch + epoch + 1,
                    network,
                    average_loss
                );
            }
        }

        return loss_history;
    }

    // MSE-training met mini-batches.
    std::vector<float> train_mini_batch(
        Sequential& network,
        Optimizer& optimizer,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets,
        std::size_t epochs,
        std::size_t batch_size,
        EpochCallback callback = {},
        std::size_t start_epoch = 0
    ) const {
        if (network.size() == 0) {
            throw std::logic_error(
                "Cannot train an empty network"
            );
        }

        if (inputs.empty()) {
            throw std::invalid_argument(
                "Training dataset cannot be empty"
            );
        }

        if (inputs.size() != targets.size()) {
            throw std::invalid_argument(
                "Inputs and targets must have the same size"
            );
        }

        if (epochs == 0) {
            throw std::invalid_argument(
                "Number of epochs must be greater than zero"
            );
        }

        if (epochs >
            std::numeric_limits<std::size_t>::max() - start_epoch) {
            throw std::invalid_argument(
                "Epoch range exceeds supported limit"
            );
        }

        if (batch_size == 0) {
            throw std::invalid_argument(
                "Batch size must be greater than zero"
            );
        }

        const auto input_shape = inputs[0].shape();
        const auto target_shape = targets[0].shape();

        if (input_shape.size() != 2 ||
            input_shape[0] != 1 ||
            target_shape.size() != 2 ||
            target_shape[0] != 1) {
            throw std::invalid_argument(
                "Each training example must have batch dimension 1"
            );
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i].shape() != input_shape ||
                targets[i].shape() != target_shape) {
                throw std::invalid_argument(
                    "All training examples must have matching shapes"
                );
            }
        }

        std::vector<float> loss_history;
        loss_history.reserve(epochs);

        for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
            float total_epoch_loss = 0.0f;

            for (
                std::size_t batch_start = 0;
                batch_start < inputs.size();
                batch_start += batch_size
            ) {
                const std::size_t current_batch_size =
                    std::min(
                        batch_size,
                        inputs.size() - batch_start
                    );

                network.zero_grad();

                float batch_loss = 0.0f;

                for (
                    std::size_t j = 0;
                    j < current_batch_size;
                    ++j
                ) {
                    const std::size_t index = batch_start + j;

                    Tensor predictions =
                        network.forward(inputs[index]);

                    const float loss =
                        mean_squared_error(
                            predictions,
                            targets[index]
                        );

                    batch_loss += loss;

                    Tensor loss_gradients =
                        mean_squared_error_backward(
                            predictions,
                            targets[index]
                        );

                    network.backward(loss_gradients, true);
                }

                const float gradient_scale =
                    1.0f /
                    static_cast<float>(current_batch_size);

                network.scale_gradients(gradient_scale);

                optimizer.step(network);

                total_epoch_loss += batch_loss;
            }

            const float average_epoch_loss =
                total_epoch_loss /
                static_cast<float>(inputs.size());

            loss_history.push_back(average_epoch_loss);

            if (callback) {
                callback(
                    start_epoch + epoch + 1,
                    network,
                    average_epoch_loss
                );
            }
        }

        return loss_history;
    }

    // ==================================================
    // CLASSIFICATION: Softmax + Cross-Entropy
    // ==================================================

    // Controleert of het netwerk eindigt met een
    // gewone Linear-laag die ruwe logits produceert.
    void validate_classification_network(
        const Sequential& network
    ) const {
        if (network.size() == 0) {
            throw std::logic_error(
                "Cannot train an empty network"
            );
        }

        if (network.layer_type(network.size() - 1) != LayerType::Linear) {
            throw std::invalid_argument(
                "Classification network must end with a Linear layer"
            );
        }
    }

    // Voert één volledige classificatietrainingsstap uit.
    float train_classification_step(
        Sequential& network,
        Optimizer& optimizer,
        const Tensor& input,
        const Tensor& target
    ) const {
        validate_classification_network(network);

        // 1. Forward pass: bereken logits.
        Tensor logits = network.forward(input);

        // 2. Zet logits om naar kansen.
        Tensor probabilities = softmax(logits);

        // 3. Bereken Cross-Entropy loss.
        const float loss =
            cross_entropy(probabilities, target);

        // 4. Gecombineerde Softmax + Cross-Entropy gradient.
        Tensor loss_gradients =
            softmax_cross_entropy_backward(
                probabilities,
                target
            );

        // 5. Backpropagation door het netwerk.
        network.backward(loss_gradients);

        // 6. Parameters bijwerken.
        optimizer.step(network);

        return loss;
    }

    // Classificatietraining met mini-batches.
    std::vector<float> train_classification_mini_batch(
        Sequential& network,
        Optimizer& optimizer,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets,
        std::size_t epochs,
        std::size_t batch_size,
        EpochCallback callback = {},
        std::size_t start_epoch = 0
    ) const {
        validate_classification_network(network);

        if (inputs.empty()) {
            throw std::invalid_argument(
                "Training dataset cannot be empty"
            );
        }

        if (inputs.size() != targets.size()) {
            throw std::invalid_argument(
                "Inputs and targets must have the same size"
            );
        }

        if (epochs == 0) {
            throw std::invalid_argument(
                "Number of epochs must be greater than zero"
            );
        }

        if (epochs >
            std::numeric_limits<std::size_t>::max() - start_epoch) {
            throw std::invalid_argument(
                "Epoch range exceeds supported limit"
            );
        }

        if (batch_size == 0) {
            throw std::invalid_argument(
                "Batch size must be greater than zero"
            );
        }

        // Controleer de vorm van ieder voorbeeld.
        const auto input_shape = inputs[0].shape();
        const auto target_shape = targets[0].shape();

        if (input_shape.size() != 2 ||
            input_shape[0] != 1 ||
            target_shape.size() != 2 ||
            target_shape[0] != 1) {
            throw std::invalid_argument(
                "Each training example must have batch dimension 1"
            );
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i].shape() != input_shape ||
                targets[i].shape() != target_shape) {
                throw std::invalid_argument(
                    "All training examples must have matching shapes"
                );
            }
        }

        std::vector<float> loss_history;
        loss_history.reserve(epochs);

        for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
            float total_epoch_loss = 0.0f;

            for (
                std::size_t batch_start = 0;
                batch_start < inputs.size();
                batch_start += batch_size
            ) {
                const std::size_t current_batch_size =
                    std::min(
                        batch_size,
                        inputs.size() - batch_start
                    );

                // 1. Reset gradients voor deze batch.
                network.zero_grad();

                float batch_loss = 0.0f;

                // 2. Verwerk ieder voorbeeld afzonderlijk.
                for (
                    std::size_t j = 0;
                    j < current_batch_size;
                    ++j
                ) {
                    const std::size_t index = batch_start + j;

                    // Forward pass: logits.
                    Tensor logits =
                        network.forward(inputs[index]);

                    // Softmax: logits -> probabilities.
                    Tensor probabilities = softmax(logits);

                    // Cross-Entropy.
                    const float loss =
                        cross_entropy(
                            probabilities,
                            targets[index]
                        );

                    batch_loss += loss;

                    // Gecombineerde gradient.
                    Tensor loss_gradients =
                        softmax_cross_entropy_backward(
                            probabilities,
                            targets[index]
                        );

                    // Accumuleer gradients.
                    network.backward(loss_gradients, true);
                }

                // 3. Gemiddelde gradient over de batch.
                const float gradient_scale =
                    1.0f /
                    static_cast<float>(current_batch_size);

                network.scale_gradients(gradient_scale);

                // 4. Eén parameterupdate per batch.
                optimizer.step(network);

                total_epoch_loss += batch_loss;
            }

            // Gemiddelde loss over alle voorbeelden.
            const float average_epoch_loss =
                total_epoch_loss /
                static_cast<float>(inputs.size());

            loss_history.push_back(average_epoch_loss);

            if (callback) {
                callback(
                    start_epoch + epoch + 1,
                    network,
                    average_epoch_loss
                );
            }
        }

        return loss_history;
    }
};
