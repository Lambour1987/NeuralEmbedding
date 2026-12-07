//1-12-2026

#include "TrainingResumeDemo.h"

#include "NetworkFactory.h"
#include "TrainingCheckpoint.h"
#include "TrainingHistory.h"
#include "GradientDescent.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

void run_training_resume_demo(
    Trainer& trainer,
    Evaluator& evaluator,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets,
    const std::string& checkpoint_file
) {
    std::cout << "\n=== Training resume test ===\n";

    constexpr std::size_t total_epochs = 6;
    constexpr std::size_t first_training_block = 3;
    constexpr std::size_t remaining_epochs =
        total_epochs - first_training_block;

    constexpr std::size_t resume_batch_size = 5;

    TrainingCheckpoint training_checkpoint;

    // 1. Ononderbroken referentietraining

    Sequential uninterrupted_network = create_network();
    GradientDescent uninterrupted_optimizer(0.05f);

    const std::vector<float> uninterrupted_losses =
    trainer.train_mini_batch(
        uninterrupted_network,
        uninterrupted_optimizer,
        inputs,
        targets,
        total_epochs,
        resume_batch_size,

        [&](std::size_t epoch,
        const Sequential& current_network,
        float training_loss) {

        // Maak een kopie zodat Evaluator een niet-const
        // Sequential kan ontvangen.
        Sequential evaluation_network = current_network;

        const float post_update_mse =
            evaluator.evaluate_mse(
                evaluation_network,
                inputs,
                targets
            );

        std::cout
            << "[Uninterrupted] Epoch " << epoch
            << " | Training loss: " << training_loss
            << " | MSE after update: " << post_update_mse
            << '\n';
    }
    );

    // 2. Eerste trainingsfase

    Sequential interrupted_network = create_network();
    GradientDescent interrupted_optimizer(0.05f);

    TrainingState training_state;
    training_state.completed_epochs = 0;
    training_state.batch_size = resume_batch_size;
    training_state.mode = TrainingMode::MiniBatch;

    TrainingHistory training_history;

    const std::vector<float> first_losses =
        trainer.train_mini_batch(
            interrupted_network,
            interrupted_optimizer,
            inputs,
            targets,
            first_training_block,
            resume_batch_size
        );

    training_history.append(first_losses);
    training_state.completed_epochs = first_training_block;

    std::cout << "Training paused after epoch "
              << training_state.completed_epochs << '\n';

    // 3. Sla model, optimizer, status en history op

    training_checkpoint.save(
        interrupted_network,
        interrupted_optimizer,
        training_state,
        training_history,
        checkpoint_file
    );

    std::cout << "Training checkpoint saved.\n";
    std::cout << "Stored loss values: "
              << training_history.size() << '\n';

    // 4. Maak een nieuw netwerk en optimizer

    Sequential resumed_network = create_network();

    // Andere learning rate om herstel te controleren.
    GradientDescent resumed_optimizer(0.9f);

    TrainingState resumed_state;
    TrainingHistory resumed_history;

    // 5. Herstel alles vanuit het checkpoint

    training_checkpoint.load(
        resumed_network,
        resumed_optimizer,
        resumed_state,
        resumed_history,
        checkpoint_file
    );

    std::cout << "\nTraining checkpoint restored.\n";

    std::cout << "Completed epochs: "
              << resumed_state.completed_epochs << '\n';

    std::cout << "Learning rate: "
              << resumed_optimizer.learning_rate() << '\n';

    std::cout << "Restored history entries: "
              << resumed_history.size() << '\n';

    // 6. Hervat de training

    std::cout << "\nResuming training...\n";

    const std::vector<float> resumed_losses =
        trainer.train_mini_batch(
            resumed_network,
            resumed_optimizer,
            inputs,
            targets,
            remaining_epochs,
            resumed_state.batch_size,

            [](std::size_t epoch,
               const Sequential&,
               float loss) {

                std::cout << "[Resume] Epoch "
                          << epoch
                          << " | Loss: "
                          << loss << '\n';
            },

            resumed_state.completed_epochs
        );

    resumed_history.append(resumed_losses);
    resumed_state.completed_epochs += remaining_epochs;

    std::cout << "\nTraining completed after "
              << resumed_state.completed_epochs
              << " epochs.\n";

    // 7. Controleer de volledige loss history

    std::cout << "\n=== Complete training history ===\n";

    for (std::size_t i = 0;
         i < resumed_history.size();
         ++i) {

        std::cout << "Epoch "
                  << i + 1
                  << " | Loss: "
                  << resumed_history.losses()[i]
                  << '\n';
    }

    if (resumed_history.size() != total_epochs) {
        throw std::runtime_error(
            "Training history does not contain all epochs."
        );
    }

    // 8. Vergelijk de loss history

    bool history_matches = true;

    for (std::size_t i = 0; i < total_epochs; ++i) {
        if (std::fabs(
                uninterrupted_losses[i] -
                resumed_history.losses()[i]
            ) > 1e-6f) {

            history_matches = false;
        }
    }

    std::cout << "\nLoss histories identical: "
              << (history_matches ? "YES" : "NO")
              << '\n';

    if (!history_matches) {
        throw std::runtime_error(
            "Resumed loss history differs from uninterrupted training."
        );
    }

    // 9. Vergelijk de uiteindelijke modellen

    bool resume_predictions_match = true;

    for (const Tensor& input : inputs) {
        const Tensor uninterrupted_prediction =
            uninterrupted_network.forward(input);

        const Tensor resumed_prediction =
            resumed_network.forward(input);

        const float difference = std::fabs(
            uninterrupted_prediction.data()[0] -
            resumed_prediction.data()[0]
        );

        if (difference > 1e-6f) {
            resume_predictions_match = false;
        }
    }

    const float uninterrupted_mse =
        evaluator.evaluate_mse(
            uninterrupted_network,
            inputs,
            targets
        );

    const float resumed_mse =
        evaluator.evaluate_mse(
            resumed_network,
            inputs,
            targets
        );

    std::cout << "\n=== Resume verification ===\n";

    std::cout << "Uninterrupted MSE: "
              << uninterrupted_mse << '\n';

    std::cout << "Resumed MSE:       "
              << resumed_mse << '\n';

    std::cout << "Predictions identical: "
              << (resume_predictions_match ? "YES" : "NO")
              << '\n';

    if (!resume_predictions_match) {
        throw std::runtime_error(
            "Resumed training differs from uninterrupted training."
        );
    }

    std::cout << "\nTraining resume verification successful!\n";
    std::cout << "Complete training history restored successfully!\n";
}