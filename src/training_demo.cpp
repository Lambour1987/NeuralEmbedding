//25-11-26
//25-11-26: Vervangen


#include "Trainer.h"
#include "Evaluator.h"
#include "ModelSerializer.h"
#include "Momentum.h"
#include "Adam.h"
#include "demo/NetworkDiagnostics.h"
#include "demo/OptimizerComparison.h"
#include "demo/ModelCheckpointDemo.h"
#include "demo/TrainingResumeDemo.h"
#include "demo/TrainingExecutionDemo.h"
#include "demo/DemoSetup.h"
#include "demo/DemoConfig.h"

#include <iostream>
#include <string>
#include <iomanip>
#include <vector>
#include <cstddef>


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
    DemoNetworks networks = create_demo_networks();      

    Evaluator evaluator;

    run_initial_diagnostics(
        networks.mini_batch,
        networks.leaky,
        networks.diagnostic,
        inputs,
        targets
    );
        // Optimizers en trainer
        GradientDescent optimizer(
        demo_config::gradient_descent_learning_rate
    );

    GradientDescent comparison_gd(
        demo_config::gradient_descent_learning_rate
    );

    Momentum comparison_momentum(
        demo_config::momentum_learning_rate,
        demo_config::momentum_coefficient
    );

    Adam comparison_adam(
        demo_config::adam_learning_rate
    );
    Trainer trainer;

    // Model checkpoint configuratie
    ModelSerializer serializer;

    const std::string checkpoint_file =
    demo_config::checkpoint_file;

    constexpr std::size_t epochs = demo_config::epochs;
    constexpr std::size_t batch_size = demo_config::batch_size;

    std::cout << std::fixed << std::setprecision(4);

    run_training_execution_demo(
        networks.online,
        networks.mini_batch,
        networks.leaky,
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
        networks.mini_batch,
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
    demo_config::resume_checkpoint_file
    );

        
    run_optimizer_comparison(
    networks.gradient_descent,
    networks.momentum,
    networks.adam,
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
