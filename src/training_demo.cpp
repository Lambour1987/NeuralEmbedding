//25-11-26
//25-11-26: Vervangen


#include "Trainer.h"
#include "Initializers.h"
#include "Evaluator.h"
#include "ModelSerializer.h"
#include "Momentum.h"
#include "Adam.h"
#include "demo/NetworkFactory.h"
#include "demo/NetworkDiagnostics.h"
#include "demo/OptimizerComparison.h"
#include "demo/ModelCheckpointDemo.h"
#include "demo/TrainingResumeDemo.h"

#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <string>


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

    run_model_checkpoint_demo(
        mini_batch_network,
        inputs,
        targets,
        serializer,
        evaluator,
        checkpoint_file
    );
   
    run_training_resume_demo(
    trainer,
    evaluator,
    inputs,
    targets,
    "training_resume.nnckpt"
    );

        
    run_optimizer_comparison(
    gradient_descent_network,
    momentum_network,
    adam_network,
    comparison_gd,
    comparison_momentum,
    comparison_adam,
    trainer,
    evaluator,
    inputs,
    targets
    );

    return 0;
}
