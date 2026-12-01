//1-12-2026

#include "ModelCheckpointDemo.h"

#include "NetworkFactory.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

void run_model_checkpoint_demo(
    Sequential& mini_batch_network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets,
    ModelSerializer& serializer,
    Evaluator& evaluator,
    const std::string& checkpoint_file
) {
    std::cout << "\n=== Model checkpoint test ===\n";

    // 1. Bewaar de voorspellingen van het oorspronkelijke netwerk.
    std::vector<Tensor> original_predictions;

    for (const Tensor& input : inputs) {
        original_predictions.push_back(
            mini_batch_network.forward(input)
        );
    }

    // 2. Sla het getrainde netwerk op.
    serializer.save(
        mini_batch_network,
        checkpoint_file
    );

    std::cout << "Model saved: "
              << checkpoint_file << '\n';

    // 3. Maak een nieuw netwerk met dezelfde architectuur.
    Sequential restored_network = create_network();

    // 4. Laad de opgeslagen parameters.
    serializer.load(
        restored_network,
        checkpoint_file
    );

    std::cout << "Model restored successfully.\n";

    // 5. Vergelijk de voorspellingen.
    bool predictions_match = true;

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        Tensor restored_prediction =
            restored_network.forward(inputs[i]);

        const float original_value =
            original_predictions[i].data()[0];

        const float restored_value =
            restored_prediction.data()[0];

        if (std::fabs(original_value - restored_value) > 1e-6f) {
            predictions_match = false;
        }
    }

    std::cout << "Predictions identical: "
              << (predictions_match ? "YES" : "NO")
              << '\n';

    if (!predictions_match) {
        throw std::runtime_error(
            "Checkpoint restoration changed predictions."
        );
    }

    // 6. Vergelijk ook de evaluatiescores.
    const float original_mse =
        evaluator.evaluate_mse(
            mini_batch_network,
            inputs,
            targets
        );

    const float restored_mse =
        evaluator.evaluate_mse(
            restored_network,
            inputs,
            targets
        );

    std::cout << "Original MSE:  "
              << original_mse << '\n';

    std::cout << "Restored MSE:  "
              << restored_mse << '\n';

    if (std::fabs(original_mse - restored_mse) > 1e-6f) {
        throw std::runtime_error(
            "Checkpoint restoration changed the MSE."
        );
    }

    std::cout << "Checkpoint verification successful!\n";
}