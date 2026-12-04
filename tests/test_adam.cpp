//30-11-2026


#include "Adam.h"
#include "Loss.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <limits>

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
    require_near(
    adam.weight_decay(), 0.0f, 1e-8f,
    "Incorrect default weight decay"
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

void test_weight_decay() {
    Sequential network;

    network.add(
        Linear(
            Tensor({2.0f}, {1, 1}),
            Tensor({3.0f}, {1})
        )
    );

    Adam adam(0.1f, 0.9f, 0.999f, 1e-8f, 0.1f);

    Tensor input({1.0f}, {1, 1});

    network.forward(input);

    // Nulgradient: Adam zelf verandert de parameters niet.
    network.backward(Tensor({0.0f}, {1, 1}));

    adam.step(network);

    // Weight: 2 - 0.1 * 0.1 * 2 = 1.98
    // Bias blijft onveranderd.

    require_near(
        network.weights(0).data()[0],
        1.98f,
        1e-5f,
        "AdamW produced an incorrect weight update"
    );

    require_near(
        network.bias(0).data()[0],
        3.0f,
        1e-5f,
        "Weight decay incorrectly changed the bias"
    );
}

void test_weight_decay_validation() {
    bool rejected = false;

    try {
        Adam adam(0.001f, 0.9f, 0.999f, 1e-8f, -0.1f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject a negative weight decay"
    );

    Adam adam;

    rejected = false;

    try {
        adam.set_weight_decay(
            std::numeric_limits<float>::infinity()
        );
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject an infinite weight decay"
    );

    require_near(
        adam.weight_decay(),
        0.0f,
        1e-8f,
        "Invalid weight decay changed the previous value"
    );
}

void test_weight_decay_is_decoupled() {
    Sequential baseline_network;
    baseline_network.add(
        Linear(
            Tensor({2.0f}, {1, 1}),
            Tensor({3.0f}, {1})
        )
    );

    Sequential decay_network;
    decay_network.add(
        Linear(
            Tensor({2.0f}, {1, 1}),
            Tensor({3.0f}, {1})
        )
    );

    Adam baseline_adam(0.1f);
    Adam decay_adam(0.1f, 0.9f, 0.999f, 1e-8f, 0.1f);

    const Tensor input({1.0f}, {1, 1});
    const Tensor gradient({1.0f}, {1, 1});

    baseline_network.forward(input);
    baseline_network.backward(gradient);

    decay_network.forward(input);
    decay_network.backward(gradient);

    baseline_adam.step(baseline_network);
    decay_adam.step(decay_network);

    require_near(
        baseline_network.weights(0).data()[0],
        1.9f,
        1e-5f,
        "Baseline Adam update is incorrect"
    );

    require_near(
        decay_network.weights(0).data()[0],
        1.88f,
        1e-5f,
        "Decoupled weight decay update is incorrect"
    );

    require_near(
        baseline_network.bias(0).data()[0],
        decay_network.bias(0).data()[0],
        1e-5f,
        "Weight decay should not affect the Adam bias update"
    );
}

} // namespace

int main() {
    try {
        test_default_values();
        test_first_update();
        test_second_update();
        test_reset();
        test_invalid_parameters();
        test_weight_decay();
        test_weight_decay_validation();
        test_weight_decay_is_decoupled();

        std::cout << "All Adam tests passed!\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Adam test failed: "
                  << error.what() << '\n';

        return 1;
    }
}
