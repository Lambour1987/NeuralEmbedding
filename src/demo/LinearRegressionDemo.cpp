//7-12-2026


#include "LinearRegressionDemo.h"

#include "GradientDescent.h"
#include "Trainer.h"

#include <iomanip>
#include <iostream>
#include <vector>

void run_linear_regression_demo() {
    // Dataset: y = 2x + 1
    std::vector<Tensor> inputs;
    std::vector<Tensor> targets;

    for (int x = -5; x <= 5; ++x) {
        inputs.emplace_back(
            std::vector<float>{static_cast<float>(x)},
            std::vector<std::size_t>{1, 1}
        );

        targets.emplace_back(
            std::vector<float>{2.0f * x + 1.0f},
            std::vector<std::size_t>{1, 1}
        );
    }

    // Eén lineaire laag: y = wx + b.
    Sequential network;

    network.add(
        Linear(
            Tensor({0.0f}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    constexpr std::size_t epochs = 200;

    std::cout << "\n=== Linear Regression Demo ===\n";

    std::cout << "Initial weights: "
              << network.weights(0).data()[0] << '\n';

    std::cout << "Initial bias: "
              << network.bias(0).data()[0] << '\n';

    const std::vector<float> losses =
        trainer.train_mini_batch(
            network,
            optimizer,
            inputs,
            targets,
            epochs,
            inputs.size()
        );

    std::cout << "\nFinal training loss: "
              << losses.back() << '\n';

    std::cout << "Learned weight: "
              << network.weights(0).data()[0] << '\n';

    std::cout << "Learned bias: "
              << network.bias(0).data()[0] << '\n';

    std::cout << "\nPredictions:\n";

    std::cout << std::fixed << std::setprecision(4);

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const Tensor prediction = network.forward(inputs[i]);

        std::cout << "x = "
                  << inputs[i].data()[0]
                  << " | target = "
                  << targets[i].data()[0]
                  << " | prediction = "
                  << prediction.data()[0]
                  << '\n';
    }
}
