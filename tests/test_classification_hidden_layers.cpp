//2-12-2026


#include "Trainer.h"
#include "Adam.h"
#include "Initializers.h"
#include "Evaluator.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

// Maakt een classificatienetwerk met een verborgen ReLU-laag.
Sequential create_xor_network()
{
    Sequential network;

    // Vaste seed voor reproduceerbare initialisatie.
    std::mt19937 generator(42);

    // Hidden layer: 2 inputfeatures -> 4 neuronen.
    auto [hidden_weights, hidden_bias] =
        initializers::he_initialize(2, 4, generator);

    // Output layer: 4 verborgen neuronen -> 2 klassen.
    auto [output_weights, output_bias] =
        initializers::xavier_initialize(4, 2, generator);

    network.add(
        LinearReLU(
            std::move(hidden_weights),
            std::move(hidden_bias)
        )
    );

    network.add(
        Linear(
            std::move(output_weights),
            std::move(output_bias)
        )
    );

    return network;
}

// Bepaalt de voorspelde klasse.
std::size_t predict_xor_class(
    Sequential& network,
    const Tensor& input
)
{
    const Tensor logits = network.forward(input);
    const Tensor probabilities = softmax(logits);

    return probabilities.data()[0] > probabilities.data()[1]
        ? 0
        : 1;
}

// Test classificatietraining met een verborgen ReLU-laag.
void test_xor_classification_mini_batch()
{
    Sequential network = create_xor_network();

    Adam optimizer(0.01f);
    Trainer trainer;

    // XOR-inputs.
    const std::vector<Tensor> inputs = {
        Tensor({0.0f, 0.0f}, {1, 2}),
        Tensor({0.0f, 1.0f}, {1, 2}),
        Tensor({1.0f, 0.0f}, {1, 2}),
        Tensor({1.0f, 1.0f}, {1, 2})
    };

    // One-hot targets.
    const std::vector<Tensor> targets = {
        Tensor({1.0f, 0.0f}, {1, 2}),
        Tensor({0.0f, 1.0f}, {1, 2}),
        Tensor({0.0f, 1.0f}, {1, 2}),
        Tensor({1.0f, 0.0f}, {1, 2})
    };

    constexpr std::size_t epochs = 3000;
    constexpr std::size_t batch_size = 4;

    std::size_t callback_count = 0;

    const std::vector<float> losses =
        trainer.train_classification_mini_batch(
            network,
            optimizer,
            inputs,
            targets,
            epochs,
            batch_size,
            [&](std::size_t epoch,
                const Sequential& current_network,
                float loss)
            {
                ++callback_count;

                assert(epoch == callback_count);
                assert(current_network.size() == 2);
                assert(std::isfinite(loss));
                assert(loss >= 0.0f);
            }
        );

    // Controleer de trainingsresultaten.
    assert(losses.size() == epochs);
    assert(callback_count == epochs);
    assert(losses.back() < losses.front());

    // Controleer alle vier XOR-voorspellingen.
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const std::size_t predicted =
            predict_xor_class(network, inputs[i]);

        const std::size_t expected =
            targets[i].data()[0] > targets[i].data()[1]
                ? 0
                : 1;

        assert(predicted == expected);
    }

    // Controleer de classificatie met de Evaluator.
    Evaluator evaluator;

    const float accuracy = evaluator.evaluate_accuracy(
        network,
        inputs,
        targets
    );

    assert(std::fabs(accuracy - 1.0f) < 1e-6f);

    // Controleer de Confusion Matrix.
    const auto confusion_matrix =
        evaluator.evaluate_confusion_matrix(
            network,
            inputs,
            targets,
            2
        );

    assert(confusion_matrix.size() == 2);

    assert(confusion_matrix[0][0] == 2);
    assert(confusion_matrix[0][1] == 0);
    assert(confusion_matrix[1][0] == 0);
    assert(confusion_matrix[1][1] == 2);

    std::cout << "Evaluator accuracy: "
              << accuracy << '\n';

    std::cout << "Evaluator XOR confusion matrix passed!\n";

    std::cout << "XOR hidden-layer classification test passed!\n";

    std::cout << "Initial loss: "
              << losses.front() << '\n';

    std::cout << "Final loss:   "
              << losses.back() << '\n';
}

int main()
{
    test_xor_classification_mini_batch();

    std::cout << "\nAll hidden-layer classification tests passed!\n";

        


    return 0;
}
