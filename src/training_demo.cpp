//25-11-26
//25-11-26: Vervangen


#include "Trainer.h"
#include "Initializers.h"
#include "Evaluator.h"
#include "ModelSerializer.h"
#include "TrainingCheckpoint.h"
#include "TrainingHistory.h"
#include "Momentum.h"
#include "Adam.h"
#include "demo/NetworkFactory.h"

#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <string>


// Sequential create_network(unsigned int seed = 2026u) {
//     Sequential network;
//     std::mt19937 generator(seed);

//     auto [weights1, bias1] =
//         initializers::he_initialize(1, 2, generator);

//     auto [weights2, bias2] =
//         initializers::he_initialize(2, 2, generator);

//     network.add(
//         LinearReLU(
//             std::move(weights1),
//             std::move(bias1)
//         )
//     );

//     network.add(
//         LinearReLU(
//             std::move(weights2),
//             std::move(bias2)
//         )
//     );

//     // Outputlaag blijft voorlopig ongewijzigd.
//     network.add(
//         Linear(
//             Tensor({1.0f, 1.0f}, {2, 1}),
//             Tensor({0.0f}, {1})
//         )
//     );

//     return network;
// }

// Sequential create_leaky_network(unsigned int seed = 2026u) {
//     Sequential network;
//     std::mt19937 generator(seed);

//     auto [weights1, bias1] =
//         initializers::he_initialize(1, 2, generator);

//     auto [weights2, bias2] =
//         initializers::he_initialize(2, 2, generator);

//     network.add(
//         LinearLeakyReLU(
//             std::move(weights1),
//             std::move(bias1)
//         )
//     );

//     network.add(
//         LinearLeakyReLU(
//             std::move(weights2),
//             std::move(bias2)
//         )
//     );

//     network.add(
//         Linear(
//             Tensor({1.0f, 1.0f}, {2, 1}),
//             Tensor({0.0f}, {1})
//         )
//     );

//     return network;
// }



void print_predictions(
    Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
) {
    std::cout << "\n"
              << std::setw(10) << "Input"
              << std::setw(15) << "Target"
              << std::setw(15) << "Prediction"
              << '\n';

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        Tensor prediction = network.forward(inputs[i]);

        std::cout << std::setw(10) << inputs[i].data()[0]
                  << std::setw(15) << targets[i].data()[0]
                  << std::setw(15) << prediction.data()[0]
                  << '\n';
    }
}


void print_final_mse(
    Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
) {
    float total_loss = 0.0f;

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        Tensor prediction = network.forward(inputs[i]);

        total_loss += mean_squared_error(
            prediction,
            targets[i]
        );
    }

    const float final_mse =
        total_loss / static_cast<float>(inputs.size());

    std::cout << "Final MSE: "
              << final_mse << '\n';
}


void inspect_activations(
    Sequential& network,
    const std::vector<Tensor>& inputs
) {
    std::cout << "\n=== Hidden layer activations ===\n";

    std::cout << std::setw(8) << "Input"
              << std::setw(12) << "h1"
              << std::setw(12) << "h2"
              << std::setw(12) << "z1"
              << std::setw(12) << "z2"
              << std::setw(12) << "a1"
              << std::setw(12) << "a2"
              << '\n';

    for (const Tensor& input : inputs) {
        network.forward(input);

        const auto& hidden1 = network.linear_output(0);
        const auto& hidden2 = network.linear_output(1);

        const Tensor activation1 = network.activation_output(0);
        const Tensor activation2 = network.activation_output(1);

        std::cout << std::setw(8) << input.data()[0];

        for (float value : hidden1.data()) {
            std::cout << std::setw(12) << value;
        }

        for (float value : hidden2.data()) {
            std::cout << std::setw(12) << value;
        }

        for (float value : activation1.data()) {
            std::cout << std::setw(12) << value;
        }

        for (float value : activation2.data()) {
            std::cout << std::setw(12) << value;
        }

        std::cout << '\n';
    }
}

//26-11-26 Nieuw
//27-11-26: Nieuw



void inspect_neuron_activity(
    Sequential& network,
    const std::vector<Tensor>& inputs
) {
    std::cout << "\n=== Neuron activity ===\n";

    for (std::size_t layer = 0; layer < 2; ++layer) {
        network.forward(inputs[0]);

        const std::size_t neuron_count =
            network.activation_output(layer).size();

        std::vector<std::size_t> positive_counts(neuron_count, 0);
        std::vector<std::size_t> negative_counts(neuron_count, 0);
        std::vector<std::size_t> zero_counts(neuron_count, 0);

        for (const Tensor& input : inputs) {
            network.forward(input);

            const Tensor& activations =
                network.activation_output(layer);

            for (std::size_t neuron = 0;
                 neuron < neuron_count;
                 ++neuron) {

                const float value = activations.data()[neuron];

                if (value > 0.0f) {
                    ++positive_counts[neuron];
                }
                else if (value < 0.0f) {
                    ++negative_counts[neuron];
                }
                else {
                    ++zero_counts[neuron];
                }
            }
        }

        std::cout << "\nLayer " << layer << ":\n";

        for (std::size_t neuron = 0;
             neuron < neuron_count;
             ++neuron) {

            std::cout << "Neuron " << neuron
                      << ": "
                      << positive_counts[neuron] << " positive, "
                      << negative_counts[neuron] << " negative, "
                      << zero_counts[neuron] << " zero\n";
        }
    }
}


void inspect_weights(const Sequential& network) {
    std::cout << "\n=== Network parameters ===\n";

    for (std::size_t layer = 0; layer < network.size(); ++layer) {
        const Tensor& weights = network.weights(layer);
        const Tensor& bias = network.bias(layer);

        std::cout << "\nLayer " << layer << '\n';

        std::cout << "Weight shape: ";
        for (std::size_t dimension : weights.shape()) {
            std::cout << dimension << " ";
        }

        std::cout << "\nWeights: ";
        for (float value : weights.data()) {
            std::cout << value << " ";
        }

        std::cout << "\nBias: ";
        for (float value : bias.data()) {
            std::cout << value << " ";
        }

        std::cout << '\n';
    }
}

//25-11-26: tijdelijke testfunctie
void inspect_initial_gradients(
    Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
) {
    network.zero_grad();

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        Tensor predictions = network.forward(inputs[i]);

        Tensor loss_gradients =
            mean_squared_error_backward(
                predictions,
                targets[i]
            );

        network.backward(loss_gradients, true);
    }

    network.scale_gradients(
        1.0f / static_cast<float>(inputs.size())
    );

    std::cout << "\n=== Initial averaged gradients ===\n";

    for (std::size_t layer = 0; layer < network.size(); ++layer) {
        std::cout << "\nLayer " << layer << '\n';

        std::cout << "Weights: ";
        for (float value : network.weight_gradients(layer).data()) {
            std::cout << value << " ";
        }

        std::cout << "\nBias: ";
        for (float value : network.bias_gradients(layer).data()) {
            std::cout << value << " ";
        }

        std::cout << '\n';
    }
}

//25-11-26: tijdelijke testfunctie
void inspect_gradients(const Sequential& network) {
    std::cout << "\n=== Gradient inspection ===\n";

    for (std::size_t layer = 0; layer < network.size(); ++layer) {
        std::cout << "\nLayer " << layer << '\n';

        std::cout << "Weight gradients: ";

        for (float value : network.weight_gradients(layer).data()) {
            std::cout << value << " ";
        }

        std::cout << "\nBias gradients: ";

        for (float value : network.bias_gradients(layer).data()) {
            std::cout << value << " ";
        }

        std::cout << '\n';
    }
}


int main() {
    // Dataset: y = x^2
    std::vector<Tensor> inputs = {
        Tensor({-2.0f}, {1, 1}),
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 0.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1}),
        Tensor({ 3.0f}, {1, 1})
    };

    std::vector<Tensor> targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({9.0f}, {1, 1})
    };

    // Bestaande trainingsnetwerken.
    Sequential online_network = create_network();
    Sequential mini_batch_network = create_network();
    Sequential leaky_network = create_leaky_network();
    Sequential diagnostic_network = create_network();

    // Nieuwe netwerken voor optimizervergelijking.
    Sequential gradient_descent_network = create_network();
    Sequential momentum_network = create_network();
    Sequential adam_network = create_network();

    Evaluator evaluator;

    std::cout << "\n=== Initial ReLU neuron activity ===\n";
    inspect_neuron_activity(mini_batch_network, inputs);

    std::cout << "\n=== Initial Leaky ReLU neuron activity ===\n";
    inspect_neuron_activity(leaky_network, inputs);

    std::cout << "\n=== Initial ReLU weights ===\n";
    inspect_weights(mini_batch_network);

    std::cout << "\n=== Initial Leaky ReLU weights ===\n";
    inspect_weights(leaky_network);

    inspect_initial_gradients(
        diagnostic_network,
        inputs,
        targets
    );

    // Learning rate blijft 0.1.
    // Optimizer en trainer
    GradientDescent optimizer(0.1f);
    GradientDescent comparison_gd(0.1f);

    Momentum comparison_momentum(0.1f, 0.9f);

    Adam comparison_adam(0.001f);

    Trainer trainer;

    // Model checkpoint configuratie
    ModelSerializer serializer;

    const std::string checkpoint_file =
    "mini_batch_relu.nnckpt";

    constexpr std::size_t epochs = 3;
    //25-11-26: tijdelijk wijzigen van: constexpr std::size_t batch_size = 2; naar
    constexpr std::size_t batch_size = 5;

    std::cout << std::fixed << std::setprecision(4);

    // Loss histories verzamelen over alle trainingsblokken.
    std::vector<float> online_losses;
    std::vector<float> mini_batch_losses;
    std::vector<float> leaky_losses;

    constexpr std::size_t checkpoint_interval = 1;
    constexpr std::size_t save_checkpoint_every = 1;

// Training opdelen in blokken van 1 epochs.
for (std::size_t checkpoint = 0;
     checkpoint < epochs;
     checkpoint += checkpoint_interval) {

    // Online gradient descent.
    std::vector<float> online_chunk =
        trainer.train(
            online_network,
            optimizer,
            inputs,
            targets,
            checkpoint_interval
        );

    for (float loss : online_chunk) {
        online_losses.push_back(loss);
    }

    
    // Mini-batch gradient descent.
    std::vector<float> mini_batch_chunk =
        trainer.train_mini_batch(
            mini_batch_network,
            optimizer,
            inputs,
            targets,
            checkpoint_interval,
            batch_size,
            [&](std::size_t local_epoch,
                const Sequential& current_network,
                float loss) {

                // Bereken het totale aantal afgeronde epochs.
                const std::size_t completed_epochs =
                    checkpoint + local_epoch;

                // Sla het model op volgens de ingestelde frequentie.
                if (completed_epochs % save_checkpoint_every == 0) {
                    serializer.save(
                        current_network,
                        checkpoint_file
                    );

                    std::cout << "\n[Checkpoint] Model saved after epoch "
                            << completed_epochs
                            << " | Loss: " << loss << '\n';
                }
            }
        );


    for (float loss : mini_batch_chunk) {
        mini_batch_losses.push_back(loss);
    }

    // std::cout << "\n=== ReLU gradient inspection ===\n";
    // inspect_gradients(mini_batch_network);
    std::cout << "\n=== ReLU gradients after epoch "
          << checkpoint + checkpoint_interval << " ===\n";
    inspect_gradients(mini_batch_network);

    // Leaky ReLU mini-batch gradient descent.
    std::vector<float> leaky_chunk =
        trainer.train_mini_batch(
            leaky_network,
            optimizer,
            inputs,
            targets,
            checkpoint_interval,
            batch_size
        );
    std::cout << "\n=== Leaky ReLU gradients after epoch "
          << checkpoint + checkpoint_interval << " ===\n";
    inspect_gradients(leaky_network);

    for (float loss : leaky_chunk) {
        leaky_losses.push_back(loss);
    }

    // Activaties bekijken na iedere 10 epochs.
    std::cout << "\n====================================\n";
    std::cout << "CHECKPOINT: " << checkpoint + checkpoint_interval
              << " EPOCHS\n";
    std::cout << "====================================\n";

    inspect_weights(mini_batch_network);

    std::cout << "\nMini-batch activations:\n";
    inspect_activations(mini_batch_network, inputs);

    inspect_weights(leaky_network);

    std::cout << "\nLeaky ReLU activations:\n";
    inspect_activations(leaky_network, inputs);

    std::cout << "\nOnline activations:\n";
    inspect_activations(online_network, inputs);
}
    
    //inspect_gradients(mini_batch_network);

    // std::cout << "\n=== Leaky ReLU gradient inspection ===\n";
    // inspect_gradients(leaky_network);

    std::cout << "\n=== Loss progression ===\n";

    std::cout << "\nOnline:\n";
    for (std::size_t i = 0; i < online_losses.size(); ++i) {
        std::cout << "Epoch " << i + 1
                << ": " << online_losses[i] << '\n';
    }

    std::cout << "\nMini-batch:\n";
    for (std::size_t i = 0; i < mini_batch_losses.size(); ++i) {
        std::cout << "Epoch " << i + 1
                << ": " << mini_batch_losses[i] << '\n';
    }

    std::cout << "\nMini-batch Leaky ReLU:\n";
    for (std::size_t i = 0; i < leaky_losses.size(); ++i) {
        std::cout << "Epoch " << i + 1
              << ": " << leaky_losses[i] << '\n';
    }

    // Resultaten vergelijken.
    std::cout << "\n=== Training comparison ===\n";

    std::cout << "Learning rate: " << optimizer.learning_rate() << '\n';
    std::cout << "Epochs:        " << epochs << '\n';
    std::cout << "Batch size:    " << batch_size << '\n';

    std::cout << "\nOnline gradient descent:\n";
    std::cout << "Loss before epoch 1 update: "
              << online_losses.front() << '\n';
    std::cout << "Loss before last epoch update: "
              << online_losses.back() << '\n';

    std::cout << "\nMini-batch ReLU:\n";
    std::cout << "Loss before epoch 1 update: "
          << mini_batch_losses.front() << '\n';
    std::cout << "Loss before last epoch update: "
          << mini_batch_losses.back() << '\n';

    std::cout << "\nMini-batch Leaky ReLU:\n";
    std::cout << "Loss before epoch 1 update: "
          << leaky_losses.front() << '\n';
    std::cout << "Loss before last epoch update: "
          << leaky_losses.back() << '\n';

    std::cout << "\n=== Online predictions ===\n";
    print_predictions(online_network, inputs, targets);


    std::cout << "\n=== Mini-batch predictions ===\n";
    print_predictions(mini_batch_network, inputs, targets);

    std::cout << "\n=== Leaky ReLU predictions ===\n";
    print_predictions(leaky_network, inputs, targets);

    std::cout << "\n=== Online network activations ===\n";
    inspect_activations(online_network, inputs);

    std::cout << "\n=== Mini-batch network activations ===\n";
    inspect_activations(mini_batch_network, inputs);

    std::cout << "\n=== Leaky ReLU network activations ===\n";
    inspect_activations(leaky_network, inputs);

    std::cout << "\n=== Final mini-batch neuron activity ===\n";
    inspect_neuron_activity(mini_batch_network, inputs);

    std::cout << "\n=== Final Leaky ReLU neuron activity ===\n";
    inspect_neuron_activity(leaky_network, inputs);

    std::cout << "\n=== Final evaluation ===\n";

    std::cout << "Online MSE: "
            << evaluator.evaluate_mse(
                online_network, inputs, targets
            ) << '\n';

    std::cout << "Mini-batch ReLU MSE: "
            << evaluator.evaluate_mse(
                mini_batch_network, inputs, targets
            ) << '\n';

    std::cout << "Mini-batch Leaky ReLU MSE: "
            << evaluator.evaluate_mse(
                leaky_network, inputs, targets
            ) << '\n';

        // ==========================================
    // MODEL CHECKPOINT: SAVE AND RESTORE
    // ==========================================

    std::cout << "\n=== Model checkpoint test ===\n";

    // 1. Voorspellingen van het oorspronkelijke netwerk bewaren.
    std::vector<Tensor> original_predictions;

    for (const Tensor& input : inputs) {
        original_predictions.push_back(
            mini_batch_network.forward(input)
        );
    }

    // 2. Het getrainde netwerk opslaan.
    serializer.save(
        mini_batch_network,
        checkpoint_file
    );

    std::cout << "Model saved: "
              << checkpoint_file << '\n';

    // 3. Een nieuw netwerk met dezelfde architectuur maken.
    Sequential restored_network = create_network();

    // 4. De opgeslagen parameters terugladen.
    serializer.load(
        restored_network,
        checkpoint_file
    );

    std::cout << "Model restored successfully.\n";

    // 5. Voorspellingen vergelijken.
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

    // 6. Ook de evaluatiescores vergelijken.
    const float original_mse =
        evaluator.evaluate_mse(
            mini_batch_network, inputs, targets
        );

    const float restored_mse =
        evaluator.evaluate_mse(
            restored_network, inputs, targets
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


   
    // ==========================================
    // TRAINING CHECKPOINT: SAVE AND RESUME
    // ==========================================

    std::cout << "\n=== Training resume test ===\n";

    constexpr std::size_t total_epochs = 6;
    constexpr std::size_t first_training_block = 3;
    constexpr std::size_t remaining_epochs =
        total_epochs - first_training_block;

    constexpr std::size_t resume_batch_size = 5;

    const std::string training_checkpoint_file =
        "training_resume.nnckpt";

    TrainingCheckpoint training_checkpoint;

    // ==========================================
    // 1. Ononderbroken referentietraining
    // ==========================================

    Sequential uninterrupted_network = create_network();
    GradientDescent uninterrupted_optimizer(0.1f);

    const std::vector<float> uninterrupted_losses =
        trainer.train_mini_batch(
            uninterrupted_network,
            uninterrupted_optimizer,
            inputs,
            targets,
            total_epochs,
            resume_batch_size
        );

    // ==========================================
    // 2. Eerste trainingsfase
    // ==========================================

    Sequential interrupted_network = create_network();
    GradientDescent interrupted_optimizer(0.1f);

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

    // Bewaar de loss van iedere afgeronde epoch.
    training_history.append(first_losses);

    training_state.completed_epochs = first_training_block;

    std::cout << "Training paused after epoch "
              << training_state.completed_epochs << '\n';

    // ==========================================
    // 3. Sla model, optimizer, status en history op
    // ==========================================

    training_checkpoint.save(
        interrupted_network,
        interrupted_optimizer,
        training_state,
        training_history,
        training_checkpoint_file
    );

    std::cout << "Training checkpoint saved.\n";
    std::cout << "Stored loss values: "
              << training_history.size() << '\n';

    // ==========================================
    // 4. Maak een nieuw netwerk en optimizer
    // ==========================================

    Sequential resumed_network = create_network();

    // Andere learning rate om herstel te controleren.
    GradientDescent resumed_optimizer(0.9f);

    TrainingState resumed_state;
    TrainingHistory resumed_history;

    // ==========================================
    // 5. Herstel alles vanuit het checkpoint
    // ==========================================

    training_checkpoint.load(
        resumed_network,
        resumed_optimizer,
        resumed_state,
        resumed_history,
        training_checkpoint_file
    );

    std::cout << "\nTraining checkpoint restored.\n";

    std::cout << "Completed epochs: "
              << resumed_state.completed_epochs << '\n';

    std::cout << "Learning rate: "
              << resumed_optimizer.learning_rate() << '\n';

    std::cout << "Restored history entries: "
              << resumed_history.size() << '\n';

    // ==========================================
    // 6. Hervat de training
    // ==========================================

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

    // Voeg de nieuwe epochs toe aan de oude geschiedenis.
    resumed_history.append(resumed_losses);

    resumed_state.completed_epochs += remaining_epochs;

    std::cout << "\nTraining completed after "
              << resumed_state.completed_epochs
              << " epochs.\n";

    // ==========================================
    // 7. Controleer de volledige loss history
    // ==========================================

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

    // ==========================================
    // 8. Vergelijk de loss history
    // ==========================================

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

    // ==========================================
    // 9. Vergelijk de uiteindelijke modellen
    // ==========================================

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

    // --------------------------------------------------
    // Vergelijking: Gradient Descent vs Momentum vs Adam
    // --------------------------------------------------

    std::cout << "\n========================================\n";
    std::cout << " OPTIMIZER COMPARISON\n";
    std::cout << "========================================\n";

    constexpr std::size_t comparison_epochs = 200;
    constexpr std::size_t comparison_batch_size = 5;

    // Gradient Descent
    std::cout << "\nTraining with Gradient Descent...\n";

        auto gd_losses = trainer.train_mini_batch(
        gradient_descent_network,
        comparison_gd,
        inputs,
        targets,
        comparison_epochs,
        comparison_batch_size
    );

    // Momentum
    std::cout << "Training with Momentum...\n";

    auto momentum_losses = trainer.train_mini_batch(
        momentum_network,
        comparison_momentum,
        inputs,
        targets,
        comparison_epochs,
        comparison_batch_size
    );

    // Adam
    std::cout << "Training with Adam...\n";

    auto adam_losses = trainer.train_mini_batch(
        adam_network,
        comparison_adam,
        inputs,
        targets,
        comparison_epochs,
        comparison_batch_size
    );

    // Resultaten vergelijken
    std::cout << "\n========== FINAL RESULTS ==========\n";

    std::cout << std::fixed << std::setprecision(8);

    std::cout << "Gradient Descent MSE: "
            << evaluator.evaluate_mse(
                    gradient_descent_network,
                    inputs,
                    targets
                )
            << '\n';

    std::cout << "Momentum MSE:         "
            << evaluator.evaluate_mse(
                    momentum_network,
                    inputs,
                    targets
                )
            << '\n';

    std::cout << "Adam MSE:             "
            << evaluator.evaluate_mse(
                    adam_network,
                    inputs,
                    targets
                )
            << '\n';

    std::cout << "===================================\n";

    std::cout << "\nInitial training losses:\n";

    std::cout << "Gradient Descent: " << gd_losses.front() << '\n';
    std::cout << "Momentum:        " << momentum_losses.front() << '\n';
    std::cout << "Adam:            " << adam_losses.front() << '\n';

    std::cout << "\nFinal training losses:\n";

    std::cout << "Gradient Descent: " << gd_losses.back() << '\n';
    std::cout << "Momentum:        " << momentum_losses.back() << '\n';
    std::cout << "Adam:            " << adam_losses.back() << '\n';
        
    return 0;
}
