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
#include "demo/DemoSetup.h"

#include <iostream>
#include <string>
#include <iomanip>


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
    "training_resume.nnckpt"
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
