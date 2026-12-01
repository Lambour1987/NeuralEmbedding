// 1-12-2026

#include "OptimizerComparison.h"

#include <iostream>
#include <iomanip>

void run_optimizer_comparison(
    Sequential& gradient_descent_network,
    Sequential& momentum_network,
    Sequential& adam_network,
    Optimizer& comparison_gd,
    Optimizer& comparison_momentum,
    Optimizer& comparison_adam,
    Trainer& trainer,
    Evaluator& evaluator,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
) {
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
}