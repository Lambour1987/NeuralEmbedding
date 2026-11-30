//30-11-2026


#include "Adam.h"
#include "Loss.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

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
    float tolerance,
    const std::string& message
) {
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(
            message +
            " | expected: " + std::to_string(expected) +
            " | actual: " + std::to_string(actual)
        );
    }
}

Sequential create_network() {
    Sequential network;

    network.add(
        Linear(
            Tensor({1.0f}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    return network;
}

// Test 1: standaardinstellingen.
void test_default_values() {
    Adam adam;

    require_near(
        adam.learning_rate(), 0.001f, 1e-8f,
        "Incorrect default learning rate"
    );

    require_near(
        adam.beta1(), 0.9f, 1e-6f,
        "Incorrect default beta1"
    );

    require_near(
        adam.beta2(), 0.999f, 1e-6f,
        "Incorrect default beta2"
    );

    require_near(
        adam.epsilon(), 1e-8f, 1e-12f,
        "Incorrect default epsilon"
    );

    require(
        adam.time_step() == 0,
        "Initial time step must be zero"
    );
}

// Test 2: eerste Adam-update.
void test_first_update() {
    Sequential network = create_network();
    Adam adam(0.1f);

    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    Tensor prediction = network.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    // Bij de eerste stap is de bias-correctie exact 1.
    // Beide gradients zijn 4.
    // De parameterupdate is ongeveer 0.1.
    require_near(
        network.weights(0).data()[0],
        0.9f,
        1e-5f,
        "Incorrect first weight update"
    );

    require_near(
        network.bias(0).data()[0],
        -0.1f,
        1e-5f,
        "Incorrect first bias update"
    );

    require(
        adam.time_step() == 1,
        "Time step must be one after first update"
    );
}

// Test 3: tweede update gebruikt de eerdere momenten.
void test_second_update() {
    Sequential network = create_network();
    Adam adam(0.1f);

    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    for (int i = 0; i < 2; ++i) {
        Tensor prediction = network.forward(input);

        Tensor gradients =
            mean_squared_error_backward(prediction, target);

        network.backward(gradients);
        adam.step(network);
    }

    require(
        adam.time_step() == 2,
        "Time step must be two after second update"
    );

    require(
        network.weights(0).data()[0] < 0.9f,
        "Second update should continue reducing the weight"
    );

    require(
        network.bias(0).data()[0] < -0.1f,
        "Second update should continue reducing the bias"
    );
}

// Test 4: reset wist de interne Adam-toestand.
void test_reset() {
    Sequential network = create_network();
    Adam adam(0.1f);

    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    Tensor prediction = network.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    adam.reset();

    require(
        adam.time_step() == 0,
        "Reset must clear the time step"
    );

    require_near(
        adam.learning_rate(), 0.1f, 1e-6f,
        "Reset must preserve the learning rate"
    );

    require_near(
        adam.beta1(), 0.9f, 1e-6f,
        "Reset must preserve beta1"
    );
}

// Test 5: ongeldige hyperparameters worden geweigerd.
void test_invalid_parameters() {
    bool rejected = false;

    try {
        Adam adam(0.0f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Adam must reject a zero learning rate");

    rejected = false;

    try {
        Adam adam(0.001f, 1.0f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Adam must reject beta1 equal to one");

    rejected = false;

    try {
        Adam adam(0.001f, 0.9f, -0.1f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Adam must reject a negative beta2");

    rejected = false;

    try {
        Adam adam(0.001f, 0.9f, 0.999f, 0.0f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Adam must reject zero epsilon");
}

} // namespace

int main() {
    try {
        test_default_values();
        test_first_update();
        test_second_update();
        test_reset();
        test_invalid_parameters();

        std::cout << "All Adam tests passed!\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Adam test failed: "
                  << error.what() << '\n';

        return 1;
    }
}
