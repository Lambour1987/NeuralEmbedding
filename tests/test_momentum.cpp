//30-11-2026


#include "Momentum.h"
#include "Loss.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(
    bool condition,
    const std::string& message
) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(
    float actual,
    float expected,
    const std::string& message
) {
    constexpr float tolerance = 0.0001f;

    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(
            message +
            " (expected " + std::to_string(expected) +
            ", got " + std::to_string(actual) + ")"
        );
    }
}

Sequential create_network() {
    Sequential network;

    Tensor weights({1.0f}, {1, 1});
    Tensor bias({0.0f}, {1});

    network.add(Linear(weights, bias));

    return network;
}

void test_construction() {
    Momentum optimizer(0.1f);

    require_near(
        optimizer.learning_rate(),
        0.1f,
        "Incorrect learning rate"
    );

    require_near(
        optimizer.momentum(),
        0.9f,
        "Incorrect default momentum"
    );
}


void test_first_update() {
    Sequential network = create_network();

    Momentum optimizer(0.1f, 0.9f);

    Tensor input({1.0f}, {1, 1});
    Tensor target({2.0f}, {1, 1});

    Tensor prediction = network.forward(input);

    Tensor gradients = mean_squared_error_backward(
        prediction,
        target
    );

    network.backward(gradients);

    optimizer.step(network);

    // First velocity = -2.
    // Updated weight = 1.2.
    // Updated bias = 0.2.

    require_near(
        network.weights(0).data()[0],
        1.2f,
        "Incorrect first Momentum weight update"
    );

    require_near(
        network.bias(0).data()[0],
        0.2f,
        "Incorrect first Momentum bias update"
    );
}


void test_second_update_uses_previous_velocity() {
    Sequential network = create_network();

    Momentum optimizer(0.1f, 0.9f);

    Tensor input({1.0f}, {1, 1});
    Tensor target({2.0f}, {1, 1});

    for (int step = 0; step < 2; ++step) {
    Tensor prediction = network.forward(input);

    Tensor gradients = mean_squared_error_backward(
        prediction,
        target
    );

    network.backward(gradients);

    std::cout << "\nStep: " << step + 1 << '\n';
    std::cout << "Prediction: " << prediction.data()[0] << '\n';
    std::cout << "Gradient: " << gradients.data()[0] << '\n';
    std::cout << "Weight gradient: "
              << network.weight_gradients(0).data()[0] << '\n';
    std::cout << "Bias gradient: "
              << network.bias_gradients(0).data()[0] << '\n';

    optimizer.step(network);

    std::cout << "Weight after update: "
              << network.weights(0).data()[0] << '\n';
    std::cout << "Bias after update: "
              << network.bias(0).data()[0] << '\n';
}

    // First update:
    // weight = 1.2, bias = 0.2, velocity = -2.0.
    //
    // Second update:
    // prediction = 1.2 * 1.0 + 0.2 = 1.4
    // gradient = 2 * (1.4 - 2.0) = -1.2
    // velocity = 0.9 * -2.0 + -1.2 = -3.0
    // weight = 1.2 - (0.1 * -3.0) = 1.5
    // bias = 0.2 - (0.1 * -3.0) = 0.5

    require_near(
        network.weights(0).data()[0],
        1.5f,
        "Momentum did not preserve previous weight velocity"
    );

    require_near(
        network.bias(0).data()[0],
        0.5f,
        "Momentum did not preserve previous bias velocity"
    );
}


void test_reset() {
    Sequential network = create_network();

    Momentum optimizer(0.1f, 0.9f);

    Tensor input({1.0f}, {1, 1});
    Tensor target({2.0f}, {1, 1});

    Tensor prediction = network.forward(input);

    Tensor gradients = mean_squared_error_backward(
        prediction,
        target
    );

    network.backward(gradients);
    optimizer.step(network);

    optimizer.reset();

    require_near(
        optimizer.learning_rate(),
        0.1f,
        "Reset unexpectedly changed learning rate"
    );

    require_near(
        optimizer.momentum(),
        0.9f,
        "Reset unexpectedly changed momentum"
    );
}

void test_invalid_parameters() {
    bool invalid_learning_rate = false;
    bool invalid_momentum = false;

    try {
        Momentum optimizer(0.0f);
    }
    catch (const std::invalid_argument&) {
        invalid_learning_rate = true;
    }

    try {
        Momentum optimizer(0.1f, 1.0f);
    }
    catch (const std::invalid_argument&) {
        invalid_momentum = true;
    }

    require(
        invalid_learning_rate,
        "Momentum accepted an invalid learning rate"
    );

    require(
        invalid_momentum,
        "Momentum accepted an invalid momentum factor"
    );
}

} // namespace

int main() {
    try {
        test_construction();
        std::cout << "Momentum construction test passed!\n";

        test_first_update();
        std::cout << "Momentum first update test passed!\n";

        test_second_update_uses_previous_velocity();
        std::cout << "Momentum velocity test passed!\n";

        test_reset();
        std::cout << "Momentum reset test passed!\n";

        test_invalid_parameters();
        std::cout << "Momentum validation test passed!\n";

        std::cout << "\nAll Momentum tests passed!\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
