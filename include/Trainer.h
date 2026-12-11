
#pragma once

#include "Activations.h"
#include "GradientDescent.h"
#include "Loss.h"
#include "Sequential.h"
#include "Evaluator.h"
#include "TrainingHistory.h"
#include "EarlyStopping.h"
#include "Momentum.h"
#include "Adam.h"
#include "OptimizerState.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>
#include <variant>
#include <cmath>

using EpochCallback = std::function<void(
    std::size_t,
    const Sequential&,
    float
)>;

//10-12-26:nieuw
struct ContrastivePair {
    Tensor first_input;
    Tensor second_input;
    bool similar;
};

class Trainer {
private:

    static Tensor flatten_embedding(const Tensor& output) {
    if (output.shape().size() != 2 ||
        output.shape()[0] != 1 ||
        output.shape()[1] == 0) {
        throw std::invalid_argument(
            "Network output must have shape [1, embedding_size]"
        );
    }

    return Tensor(
        output.data(),
        { output.shape()[1] }
    );
}

    static Tensor reshape_embedding_gradient(const Tensor& gradient) {
        if (gradient.shape().size() != 1 ||
            gradient.shape()[0] == 0) {
            throw std::invalid_argument(
                "Embedding gradient must be one-dimensional"
            );
        }

        return Tensor(
            gradient.data(),
            { 1, gradient.shape()[0] }
        );
    }
    using OptimizerStateSnapshot =
        std::variant<std::monostate, MomentumState, AdamState>;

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
        validate_example_shapes(network, input, target);

        Tensor predictions = network.forward(input);

        const float loss =
            mean_squared_error(predictions, target);

        Tensor loss_gradients =
            mean_squared_error_backward(predictions, target);

        network.backward(loss_gradients);

        optimizer.step(network);

        return loss;
    }
float train_contrastive_step(
    Sequential& network,
    Optimizer& optimizer,
    const ContrastivePair& pair,
    float margin = 1.0f
) const {
    if (network.size() == 0) {
        throw std::invalid_argument(
            "Cannot train an empty network"
        );
    }

    if (!std::isfinite(margin) || margin <= 0.0f) {
        throw std::invalid_argument(
            "Contrastive margin must be positive and finite"
        );
    }

    const Tensor& first_input = pair.first_input;
    const Tensor& second_input = pair.second_input;

    const auto& input_weight_shape =
        network.weights(0).shape();

    if (input_weight_shape.size() != 2) {
        throw std::logic_error(
            "Network has invalid input weight dimensions"
        );
    }

    const std::size_t expected_features =
        input_weight_shape[0];

    if (first_input.shape().size() != 2 ||
        second_input.shape().size() != 2 ||
        first_input.shape()[0] != 1 ||
        second_input.shape()[0] != 1 ||
        first_input.shape()[1] != expected_features ||
        second_input.shape() != first_input.shape()) {
        throw std::invalid_argument(
            "Contrastive inputs must have matching shape [1, features]"
        );
    }

    for (float value : first_input.data()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "First input contains non-finite values"
            );
        }
    }

    for (float value : second_input.data()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Second input contains non-finite values"
            );
        }
    }

    // Begin met schone gradiënten.
    network.zero_grad();

    // Bereken beide embeddings.
    const Tensor first_embedding = flatten_embedding(
        network.forward(first_input)
    );

    const Tensor second_embedding = flatten_embedding(
        network.forward(second_input)
    );

    // Bereken de contrastive loss.
    const float loss = contrastive_loss(
        first_embedding,
        second_embedding,
        pair.similar,
        margin
    );

    // Bereken de gradiënten voor beide embeddings.
    const ContrastiveGradients embedding_gradients =
        contrastive_loss_backward(
            first_embedding,
            second_embedding,
            pair.similar,
            margin
        );

    // Backward voor de eerste input.
    network.forward(first_input);

    network.backward(
        reshape_embedding_gradient(
            embedding_gradients.first
        ),
        false
    );

    // Backward voor de tweede input.
    // Voeg de gradiënten toe aan de eerste.
    network.forward(second_input);

    network.backward(
        reshape_embedding_gradient(
            embedding_gradients.second
        ),
        true
    );

    // Eén update met beide gradiënten.
    optimizer.step(network);

    return loss;
}

// Contrastive learning met mini-batches.
std::vector<float> train_contrastive_mini_batch(
    Sequential& network,
    Optimizer& optimizer,
    const std::vector<ContrastivePair>& pairs,
    std::size_t epochs,
    std::size_t batch_size,
    float margin = 1.0f,
    EpochCallback callback = {},
    std::size_t start_epoch = 0
) const {
    validate_contrastive_training_request(
        network,
        pairs,
        epochs,
        start_epoch,
        margin
    );

    validate_batch_size(batch_size);

    std::vector<float> loss_history;
    loss_history.reserve(epochs);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        double total_epoch_loss = 0.0;

        for (
            std::size_t batch_start = 0;
            batch_start < pairs.size();
        ) {
            const std::size_t current_batch_size =
                std::min(
                    batch_size,
                    pairs.size() - batch_start
                );

            network.zero_grad();

            double batch_loss = 0.0;
            bool has_accumulated_gradients = false;

            for (
                std::size_t j = 0;
                j < current_batch_size;
                ++j
            ) {
                const ContrastivePair& pair =
                    pairs[batch_start + j];

                // Bereken beide embeddings.
                const Tensor first_embedding =
                    flatten_embedding(
                        network.forward(pair.first_input)
                    );

                const Tensor second_embedding =
                    flatten_embedding(
                        network.forward(pair.second_input)
                    );

                // Bereken de loss.
                const float loss = contrastive_loss(
                    first_embedding,
                    second_embedding,
                    pair.similar,
                    margin
                );

                batch_loss += static_cast<double>(loss);

                // Bereken beide embeddinggradiënten.
                const ContrastiveGradients gradients =
                    contrastive_loss_backward(
                        first_embedding,
                        second_embedding,
                        pair.similar,
                        margin
                    );

                // Backward voor de eerste input.
                network.forward(pair.first_input);

                network.backward(
                    reshape_embedding_gradient(
                        gradients.first
                    ),
                    has_accumulated_gradients
                );

                has_accumulated_gradients = true;

                // Backward voor de tweede input.
                network.forward(pair.second_input);

                network.backward(
                    reshape_embedding_gradient(
                        gradients.second
                    ),
                    true
                );
            }

            // Gemiddelde gradient over het aantal paren.
            const float gradient_scale =
                1.0f /
                static_cast<float>(current_batch_size);

            network.scale_gradients(gradient_scale);

            // Eén parameterupdate per batch.
            optimizer.step(network);

            total_epoch_loss += batch_loss;

            batch_start += current_batch_size;
        }

        const float average_epoch_loss =
            static_cast<float>(
                total_epoch_loss /
                static_cast<double>(pairs.size())
            );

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
    validate_training_request(
        network,
        inputs,
        targets,
        epochs,
        start_epoch
    );

    validate_dataset_shapes(network, inputs, targets);

    std::vector<float> loss_history;
    loss_history.reserve(epochs);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        double total_loss = 0.0f;

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            total_loss += static_cast<double>(
            train_step(
                network,
                optimizer,
                inputs[i],
                targets[i]
    )
);
        }

        const float average_loss = static_cast<float>(
        total_loss / static_cast<double>(inputs.size())
    );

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
    validate_training_request(
        network,
        inputs,
        targets,
        epochs,
        start_epoch
    );

    validate_batch_size(batch_size);

    validate_dataset_shapes(network, inputs, targets);

    std::vector<float> loss_history;
    loss_history.reserve(epochs);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        double total_epoch_loss = 0.0;

        for (
            std::size_t batch_start = 0;
            batch_start < inputs.size();
        ) {
            const std::size_t current_batch_size =
                std::min(
                    batch_size,
                    inputs.size() - batch_start
                );

            network.zero_grad();

            double batch_loss = 0.0;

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

                batch_loss += static_cast<double>(loss);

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

            batch_start += current_batch_size;
        }

        const float average_epoch_loss = static_cast<float>(
    total_epoch_loss / static_cast<double>(inputs.size())
    );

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
    // REGRESSION: mini-batch training with validation
    // ==================================================

TrainingHistory train_mini_batch_with_validation(
    Sequential& network,
    Optimizer& optimizer,
    const std::vector<Tensor>& training_inputs,
    const std::vector<Tensor>& training_targets,
    const std::vector<Tensor>& validation_inputs,
    const std::vector<Tensor>& validation_targets,
    std::size_t epochs,
    std::size_t batch_size,
    EpochCallback callback = {},
    std::size_t start_epoch = 0
) const {
    // Controleer de trainingsdata en trainingsinstellingen.
    validate_training_request(
        network,
        training_inputs,
        training_targets,
        epochs,
        start_epoch
    );

    validate_batch_size(batch_size);

    validate_dataset_shapes(
        network,
        training_inputs,
        training_targets
    );

    validate_dataset_shapes(
        network,
        validation_inputs,
        validation_targets
    );

    Evaluator evaluator;

    evaluator.evaluate_mse(
        network,
        validation_inputs,
        validation_targets
    );

    TrainingHistory history;

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {

        // Train precies één epoch.
        const std::vector<float> epoch_losses =
            train_mini_batch(
                network,
                optimizer,
                training_inputs,
                training_targets,
                1,
                batch_size
            );

        const float training_loss = epoch_losses.front();

        // Evalueer na de parameterupdate.
        const float validation_loss =
            evaluator.evaluate_mse(
                network,
                validation_inputs,
                validation_targets
            );

        history.append_training(training_loss);
        history.append_validation(validation_loss);

        if (callback) {
            callback(
                start_epoch + epoch + 1,
                network,
                training_loss
            );
        }
    }

    return history;
}


TrainingHistory train_mini_batch_with_early_stopping(
    Sequential& network,
    Optimizer& optimizer,
    const std::vector<Tensor>& training_inputs,
    const std::vector<Tensor>& training_targets,
    const std::vector<Tensor>& validation_inputs,
    const std::vector<Tensor>& validation_targets,
    std::size_t epochs,
    std::size_t batch_size,
    EarlyStoppingConfig early_stopping_config = {},
    EpochCallback callback = {},
    std::size_t start_epoch = 0
) const {
    // ==================================================
    // VALIDATION
    // ==================================================

    validate_training_request(
        network,
        training_inputs,
        training_targets,
        epochs,
        start_epoch
    );

    validate_batch_size(batch_size);

    validate_dataset_shapes(
        network,
        training_inputs,
        training_targets
    );

validate_dataset_shapes(
        network,
        validation_inputs,
        validation_targets
    );

    // Validate Early Stopping configuration.
    EarlyStopping early_stopping(early_stopping_config);

    // Validate validation data before training.
    Evaluator evaluator;

    evaluator.evaluate_mse(
        network,
        validation_inputs,
        validation_targets
    );

    // ==================================================
    // INITIALIZATION
    // ==================================================

    TrainingHistory history;

    std::vector<LayerParameters> best_parameters;
    OptimizerStateSnapshot best_optimizer_state;
    best_parameters.reserve(network.size());

    std::size_t best_epoch = 0;
    bool stopped_early = false;

    // ==================================================
    // TRAINING
    // ==================================================

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {

        // Train exactly one epoch.
        const std::vector<float> epoch_losses =
            train_mini_batch(
                network,
                optimizer,
                training_inputs,
                training_targets,
                1,
                batch_size
            );

        const float training_loss = epoch_losses.front();

        // Evaluate validation performance.
        const float validation_loss =
            evaluator.evaluate_mse(
                network,
                validation_inputs,
                validation_targets
            );

        history.append_training(training_loss);
        history.append_validation(validation_loss);

        const std::size_t current_epoch =
            start_epoch + epoch + 1;

        // Save the best model parameters.
        if (early_stopping.update(validation_loss)) {

            best_parameters.clear();

            for (std::size_t i = 0; i < network.size(); ++i) {
                best_parameters.push_back({
                    network.layer_type(i),
                    network.weights(i),
                    network.bias(i),
                    network.negative_slope(i)
                });
            }

            best_epoch = current_epoch;
            best_optimizer_state = capture_optimizer_state(optimizer);
        }

        // Preserve callback behavior.
        if (callback) {
            callback(
                current_epoch,
                network,
                training_loss
            );
        }

        // Stop when patience is reached.
        if (early_stopping.should_stop()) {
            stopped_early = (epoch + 1 < epochs);
            break;
        }
    }

    // ==================================================
    // RESTORE BEST MODEL
    // ==================================================

    network.set_parameters(best_parameters);
    restore_optimizer_state(optimizer, best_optimizer_state);

    // ==================================================
    // STORE RESULTS
    // ==================================================

    history.set_early_stopping_result(
        early_stopping.best_loss(),
        best_epoch,
        stopped_early
    );

    return history;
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
        validate_example_shapes(network, input, target);
        validate_classification_target(target);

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
    // Controleer of het netwerk geschikt is voor classificatie.
    validate_classification_network(network);

    // Centrale dataset- en epochvalidatie.
    validate_training_request(
        network,
        inputs,
        targets,
        epochs,
        start_epoch
    );

    validate_batch_size(batch_size);

    validate_classification_dataset(
        network,
        inputs,
        targets
    );

    std::vector<float> loss_history;
    loss_history.reserve(epochs);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        double total_epoch_loss = 0.0;

        for (
            std::size_t batch_start = 0;
            batch_start < inputs.size();
        ) {
            const std::size_t current_batch_size =
                std::min(
                    batch_size,
                    inputs.size() - batch_start
                );

            network.zero_grad();

            double batch_loss = 0.0;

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

                batch_loss += static_cast<double>(loss);

                // Gecombineerde gradient.
                Tensor loss_gradients =
                    softmax_cross_entropy_backward(
                        probabilities,
                        targets[index]
                    );

                network.backward(loss_gradients, true);
            }

            // Gemiddelde gradient over de batch.
            const float gradient_scale =
                1.0f /
                static_cast<float>(current_batch_size);

            network.scale_gradients(gradient_scale);

            // Eén parameterupdate per batch.
            optimizer.step(network);

            total_epoch_loss += batch_loss;

            batch_start += current_batch_size;
        }

        const float average_epoch_loss = static_cast<float>(
        total_epoch_loss / static_cast<double>(inputs.size())
    );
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

private:
    OptimizerStateSnapshot capture_optimizer_state(
        const Optimizer& optimizer
    ) const {
        switch (optimizer.type()) {
        case OptimizerType::GradientDescent:
            if (dynamic_cast<const GradientDescent*>(&optimizer) == nullptr) {
                throw std::logic_error(
                    "Optimizer type does not match its implementation"
                );
            }
            return std::monostate{};

        case OptimizerType::Momentum: {
            const auto* momentum =
                dynamic_cast<const Momentum*>(&optimizer);

            if (momentum == nullptr) {
                throw std::logic_error(
                    "Optimizer type does not match its implementation"
                );
            }

            return momentum->get_state();
        }

        case OptimizerType::Adam: {
            const auto* adam =
                dynamic_cast<const Adam*>(&optimizer);

            if (adam == nullptr) {
                throw std::logic_error(
                    "Optimizer type does not match its implementation"
                );
            }

            return adam->get_state();
        }
        }

        throw std::logic_error("Unsupported optimizer type");
    }

    void restore_optimizer_state(
        Optimizer& optimizer,
        const OptimizerStateSnapshot& snapshot
    ) const {
        switch (optimizer.type()) {
        case OptimizerType::GradientDescent:
            if (dynamic_cast<GradientDescent*>(&optimizer) == nullptr ||
                !std::holds_alternative<std::monostate>(snapshot)) {
                throw std::logic_error(
                    "Optimizer state does not match optimizer type"
                );
            }
            return;

        case OptimizerType::Momentum: {
            auto* momentum = dynamic_cast<Momentum*>(&optimizer);
            const auto* state = std::get_if<MomentumState>(&snapshot);

            if (momentum == nullptr || state == nullptr) {
                throw std::logic_error(
                    "Optimizer state does not match optimizer type"
                );
            }

            momentum->set_state(*state);
            return;
        }

        case OptimizerType::Adam: {
            auto* adam = dynamic_cast<Adam*>(&optimizer);
            const auto* state = std::get_if<AdamState>(&snapshot);

            if (adam == nullptr || state == nullptr) {
                throw std::logic_error(
                    "Optimizer state does not match optimizer type"
                );
            }

            adam->set_state(*state);
            return;
        }
        }

        throw std::logic_error("Unsupported optimizer type");
    }
    void validate_training_request(
        const Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets,
        std::size_t epochs,
        std::size_t start_epoch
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
    }

    void validate_batch_size(
        std::size_t batch_size
    ) const {
        if (batch_size == 0) {
            throw std::invalid_argument(
                "Batch size must be greater than zero"
            );
        }
    }

void validate_contrastive_training_request(
    const Sequential& network,
    const std::vector<ContrastivePair>& pairs,
    std::size_t epochs,
    std::size_t start_epoch,
    float margin
) const {
    if (network.size() == 0) {
        throw std::logic_error(
            "Cannot train an empty network"
        );
    }

    if (pairs.empty()) {
        throw std::invalid_argument(
            "Contrastive dataset cannot be empty"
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

    if (!std::isfinite(margin) || margin <= 0.0f) {
        throw std::invalid_argument(
            "Contrastive margin must be positive and finite"
        );
    }

    const auto& input_weight_shape =
        network.weights(0).shape();

    if (input_weight_shape.size() != 2 ||
        input_weight_shape[0] == 0) {
        throw std::logic_error(
            "Network has invalid input weight dimensions"
        );
    }

    const std::size_t expected_features =
        input_weight_shape[0];

    for (const ContrastivePair& pair : pairs) {
        validate_contrastive_pair(
            pair,
            expected_features
        );
    }
}

void validate_contrastive_pair(
    const ContrastivePair& pair,
    std::size_t expected_features
) const {
    const Tensor& first_input = pair.first_input;
    const Tensor& second_input = pair.second_input;

    if (first_input.shape().size() != 2 ||
        second_input.shape().size() != 2 ||
        first_input.shape()[0] != 1 ||
        second_input.shape()[0] != 1 ||
        first_input.shape()[1] != expected_features ||
        second_input.shape() != first_input.shape()) {
        throw std::invalid_argument(
            "Contrastive inputs must have matching shape [1, features]"
        );
    }

    for (float value : first_input.data()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "First input contains non-finite values"
            );
        }
    }

    for (float value : second_input.data()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Second input contains non-finite values"
            );
        }
    }
}

void validate_example_shapes(
    const Sequential& network,
    const Tensor& input,
    const Tensor& target
) const {
    if (network.size() == 0) {
        throw std::logic_error(
            "Cannot validate data for an empty network"
        );
    }

    const auto& input_weight_shape =
        network.weights(0).shape();

    const auto& output_weight_shape =
        network.weights(network.size() - 1).shape();

    if (input_weight_shape.size() != 2 ||
        output_weight_shape.size() != 2) {
        throw std::logic_error(
            "Network contains invalid weight dimensions"
        );
    }

    const std::size_t expected_input_features =
        input_weight_shape[0];

    const std::size_t expected_output_features =
        output_weight_shape[1];

    if (input.shape().size() != 2 ||
        input.shape()[0] != 1 ||
        input.shape()[1] != expected_input_features) {
        throw std::invalid_argument(
            "Input shape does not match network input dimensions"
        );
    }

    if (target.shape().size() != 2 ||
        target.shape()[0] != 1 ||
        target.shape()[1] != expected_output_features) {
        throw std::invalid_argument(
            "Target shape does not match network output dimensions"
        );
    }

    for (float value : input.data()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Input contains a non-finite value"
            );
        }
    }

    for (float value : target.data()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Target contains a non-finite value"
            );
        }
    }
}
void validate_dataset_shapes(
    const Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
) const {
    if (inputs.empty() || targets.empty()) {
        throw std::invalid_argument(
            "Dataset cannot be empty"
        );
    }

    if (inputs.size() != targets.size()) {
        throw std::invalid_argument(
            "Inputs and targets must have the same size"
        );
    }

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        validate_example_shapes(
            network,
            inputs[i],
            targets[i]
        );
    }
}

void validate_classification_target(
        const Tensor& target
    ) const {
        if (target.shape().size() != 2 ||
            target.shape()[0] != 1 ||
            target.shape()[1] == 0) {
            throw std::invalid_argument(
                "Classification target must be a non-empty row"
            );
        }

        double probability_sum = 0.0;

        for (float value : target.data()) {
            if (!std::isfinite(value) ||
                value < 0.0f ||
                value > 1.0f) {
                throw std::invalid_argument(
                    "Classification targets must contain valid probabilities"
                );
            }

            probability_sum += static_cast<double>(value);
        }

        if (std::fabs(probability_sum - 1.0) > 1e-4) {
            throw std::invalid_argument(
                "Classification target probabilities must sum to 1"
            );
        }
    }

    void validate_classification_dataset(
        const Sequential& network,
        const std::vector<Tensor>& inputs,
        const std::vector<Tensor>& targets
    ) const {
        validate_dataset_shapes(network, inputs, targets);

        for (const Tensor& target : targets) {
            validate_classification_target(target);
        }
    }


};
