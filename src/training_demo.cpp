//25-11-26
//25-11-26: Vervangen


#include "Trainer.h"
#include "Evaluator.h"
#include "ModelSerializer.h"
#include "Momentum.h"
#include "Adam.h"
#include "demo/NetworkFactory.h"
#include "demo/NetworkDiagnostics.h"
#include "demo/OptimizerComparison.h"
#include "demo/ModelCheckpointDemo.h"
#include "demo/TrainingResumeDemo.h"
#include "demo/TrainingExecutionDemo.h"

#include <iostream>
#include <string>
#include <iomanip>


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

    run_training_execution_demo(
        online_network,
        mini_batch_network,
        leaky_network,
        optimizer,
        trainer,
        serializer,
        evaluator,
        inputs,
        targets,
        checkpoint_file,
        epochs,
        batch_size
    );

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
