//25-11-26


#include "GradientDescent.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_non_finite_gradient_preserves_parameters() {
    auto verify_gradient = [](float gradient) {
        GradientDescent optimizer(0.1f);

        Sequential network;
        network.add(Linear(
            Tensor({2.0f}, {1, 1}),
            Tensor({3.0f}, {1})
        ));

        network.forward(Tensor({1.0f}, {1, 1}));
        network.backward(Tensor({gradient}, {1, 1}));

        const Tensor original_weights = network.weights(0);
        const Tensor original_bias = network.bias(0);

        bool rejected = false;

        try {
            optimizer.step(network);
        }
        catch (const std::overflow_error&) {
            rejected = true;
        }

        check(
            rejected,
            "Non-finite gradient was not rejected"
        );

        check(
            network.weights(0).data() == original_weights.data(),
            "Non-finite gradient changed weights"
        );

        check(
            network.bias(0).data() == original_bias.data(),
            "Non-finite gradient changed bias"
        );
    };

    verify_gradient(std::numeric_limits<float>::quiet_NaN());
    verify_gradient(std::numeric_limits<float>::infinity());
}


void test_later_layer_overflow_preserves_parameters() {
    GradientDescent optimizer(2.0f);

    Sequential network;

    // Eerste laag produceert een output van 1.
    network.add(Linear(
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1})
    ));

    // Tweede laag krijgt daardoor een weight gradient
    // die bij de parameterupdate tot overflow leidt.
    network.add(Linear(
        Tensor({0.0f}, {1, 1}),
        Tensor({0.0f}, {1})
    ));

    network.forward(Tensor({0.0f}, {1, 1}));

    network.backward(
        Tensor({std::numeric_limits<float>::max()}, {1, 1})
    );

    const Tensor original_weights_0 = network.weights(0);
    const Tensor original_bias_0 = network.bias(0);
    const Tensor original_weights_1 = network.weights(1);
    const Tensor original_bias_1 = network.bias(1);

    bool overflow_rejected = false;

    try {
        optimizer.step(network);
    }
    catch (const std::overflow_error&) {
        overflow_rejected = true;
    }

    check(
        overflow_rejected,
        "Later layer overflow was not rejected"
    );

    check(
        network.weights(0).data() == original_weights_0.data(),
        "Earlier layer weights changed after later layer overflow"
    );

    check(
        network.bias(0).data() == original_bias_0.data(),
        "Earlier layer bias changed after later layer overflow"
    );

    check(
        network.weights(1).data() == original_weights_1.data(),
        "Later layer weights changed after overflow"
    );

    check(
        network.bias(1).data() == original_bias_1.data(),
        "Later layer bias changed after overflow"
    );
}


void test_empty_network_rejected() {
    GradientDescent optimizer(0.1f);

    Sequential network;

    bool rejected = false;

    try {
        optimizer.step(network);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    check(
        rejected,
        "Gradient Descent accepted an empty network"
    );
}


void test_l2_regularization() {
    GradientDescent optimizer(0.1f, 0.5f);

    Sequential network;

    network.add(Linear(
        Tensor({2.0f, -4.0f}, {2, 1}),
        Tensor({3.0f}, {1})
    ));

    network.forward(Tensor({1.0f, 1.0f}, {1, 2}));

    // Data gradients zijn nul.
    network.backward(Tensor({0.0f}, {1, 1}));

    optimizer.step(network);

    // w_new = w - learning_rate * (gradient + lambda * w)
    //
    // w1 = 2 - 0.1 * (0 + 0.5 * 2) = 1.9
    // w2 = -4 - 0.1 * (0 + 0.5 * -4) = -3.8

    check(
        std::fabs(network.weights(0).data()[0] - 1.9f) < 1e-5f,
        "L2 regularization produced an incorrect first weight"
    );

    check(
        std::fabs(network.weights(0).data()[1] - (-3.8f)) < 1e-5f,
        "L2 regularization produced an incorrect second weight"
    );

    // Bias mag niet door L2 veranderen.
    check(
        std::fabs(network.bias(0).data()[0] - 3.0f) < 1e-5f,
        "L2 regularization incorrectly changed the bias"
    );
}

void test_l2_disabled_preserves_original_behavior() {
    GradientDescent optimizer(0.1f);

    Sequential network;

    network.add(Linear(
        Tensor({2.0f}, {1, 1}),
        Tensor({3.0f}, {1})
    ));

    network.forward(Tensor({1.0f}, {1, 1}));
    network.backward(Tensor({1.0f}, {1, 1}));

    optimizer.step(network);

    check(
        std::fabs(network.weights(0).data()[0] - 1.9f) < 1e-5f,
        "Default L2 setting changed original weight update"
    );

    check(
        std::fabs(network.bias(0).data()[0] - 2.9f) < 1e-5f,
        "Default L2 setting changed original bias update"
    );

    check(
        optimizer.l2_lambda() == 0.0f,
        "Default L2 lambda should be zero"
    );
}

void test_l2_lambda_validation() {
    GradientDescent optimizer(0.1f);

    bool negative_rejected = false;
    bool infinity_rejected = false;
    bool nan_rejected = false;

    try {
        optimizer.set_l2_lambda(-0.1f);
    }
    catch (const std::invalid_argument&) {
        negative_rejected = true;
    }

    try {
        optimizer.set_l2_lambda(
            std::numeric_limits<float>::infinity()
        );
    }
    catch (const std::invalid_argument&) {
        infinity_rejected = true;
    }

    try {
        optimizer.set_l2_lambda(
            std::numeric_limits<float>::quiet_NaN()
        );
    }
    catch (const std::invalid_argument&) {
        nan_rejected = true;
    }

    check(negative_rejected, "Negative L2 lambda was accepted");
    check(infinity_rejected, "Infinite L2 lambda was accepted");
    check(nan_rejected, "NaN L2 lambda was accepted");

    // Een ongeldige instelling mag de oude waarde niet wijzigen.
    check(
        optimizer.l2_lambda() == 0.0f,
        "Invalid L2 lambda changed the previous value"
    );
}

void test_l1_regularization() {
    GradientDescent optimizer(0.1f, 0.0f, 0.5f);

    Sequential network;

    network.add(Linear(
        Tensor({2.0f, -4.0f, 0.0f}, {3, 1}),
        Tensor({3.0f}, {1})
    ));

    network.forward(Tensor({1.0f, 1.0f, 1.0f}, {1, 3}));
    network.backward(Tensor({0.0f}, {1, 1}));

    optimizer.step(network);

    // w1 = 2 - 0.1 * 0.5 = 1.95
    // w2 = -4 - 0.1 * -0.5 = -3.95
    // w3 = 0 - 0.1 * 0 = 0

    check(
        std::fabs(network.weights(0).data()[0] - 1.95f) < 1e-5f,
        "L1 regularization produced an incorrect positive weight"
    );

    check(
        std::fabs(network.weights(0).data()[1] - (-3.95f)) < 1e-5f,
        "L1 regularization produced an incorrect negative weight"
    );

    check(
        std::fabs(network.weights(0).data()[2]) < 1e-5f,
        "L1 regularization incorrectly changed a zero weight"
    );

    check(
        std::fabs(network.bias(0).data()[0] - 3.0f) < 1e-5f,
        "L1 regularization incorrectly changed the bias"
    );
}

void test_combined_l1_l2_regularization() {
    GradientDescent optimizer(0.1f, 0.5f, 0.25f);

    Sequential network;

    network.add(Linear(
        Tensor({2.0f, -4.0f}, {2, 1}),
        Tensor({3.0f}, {1})
    ));

    network.forward(Tensor({1.0f, 1.0f}, {1, 2}));
    network.backward(Tensor({0.0f}, {1, 1}));

    optimizer.step(network);

    // w1 = 2 - 0.1 * (0 + 0.5*2 + 0.25)
    // w1 = 1.875
    //
    // w2 = -4 - 0.1 * (0 - 2 - 0.25)
    // w2 = -3.775

    check(
        std::fabs(network.weights(0).data()[0] - 1.875f) < 1e-5f,
        "Combined L1/L2 produced an incorrect positive weight"
    );

    check(
        std::fabs(network.weights(0).data()[1] - (-3.775f)) < 1e-5f,
        "Combined L1/L2 produced an incorrect negative weight"
    );
}

void test_l1_lambda_validation() {
    GradientDescent optimizer(0.1f);

    bool negative_rejected = false;
    bool infinity_rejected = false;
    bool nan_rejected = false;

    try {
        optimizer.set_l1_lambda(-0.1f);
    }
    catch (const std::invalid_argument&) {
        negative_rejected = true;
    }

    try {
        optimizer.set_l1_lambda(
            std::numeric_limits<float>::infinity()
        );
    }
    catch (const std::invalid_argument&) {
        infinity_rejected = true;
    }

    try {
        optimizer.set_l1_lambda(
            std::numeric_limits<float>::quiet_NaN()
        );
    }
    catch (const std::invalid_argument&) {
        nan_rejected = true;
    }

    check(negative_rejected, "Negative L1 lambda was accepted");
    check(infinity_rejected, "Infinite L1 lambda was accepted");
    check(nan_rejected, "NaN L1 lambda was accepted");

    check(
        optimizer.l1_lambda() == 0.0f,
        "Invalid L1 lambda changed the previous value"
    );
}


int main() {
    try {
        // Test 1: Optimizer aanmaken met learning rate 0.1
        GradientDescent optimizer(0.1f);

        check(
            std::fabs(optimizer.learning_rate() - 0.1f) < 1e-6f,
            "Incorrect learning rate"
        );

        std::cout << "GradientDescent construction test passed!\n";

        // Test 2: Optimizer voert een parameterupdate uit
        Sequential network;

        LinearReLU hidden_layer(
            Tensor({1.0f, 0.0f, 0.0f, 1.0f}, {2, 2}),
            Tensor({0.0f, -3.0f}, {2})
        );

        Linear output_layer(
            Tensor({2.0f, 3.0f}, {2, 1}),
            Tensor({0.0f}, {1})
        );

        network.add(std::move(hidden_layer));
        network.add(std::move(output_layer));

        Tensor input({1.0f, 2.0f}, {1, 2});

        Tensor prediction = network.forward(input);

        check(
            std::fabs(prediction.data()[0] - 2.0f) < 1e-5f,
            "Unexpected prediction before update"
        );

        // Gradient van de MSE-loss voor target 0
        Tensor loss_gradients({4.0f}, {1, 1});

        network.backward(loss_gradients);

        optimizer.step(network);

        // Controleer de voorspelling na de parameterupdate
        Tensor updated_prediction = network.forward(input);

        check(
            std::fabs(updated_prediction.data()[0] - (-0.4f)) < 1e-5f,
            "GradientDescent produced an incorrect update"
        );

        std::cout << "GradientDescent update test passed!\n";

        // Test 3: Ongeldige learning rates weigeren
        bool zero_rejected = false;
        bool negative_rejected = false;
        bool infinity_rejected = false;
        bool nan_rejected = false;

        try {
            GradientDescent invalid_optimizer(0.0f);
        }
        catch (const std::invalid_argument&) {
            zero_rejected = true;
        }

        try {
            GradientDescent invalid_optimizer(-0.1f);
        }
        catch (const std::invalid_argument&) {
            negative_rejected = true;
        }

        try {
            GradientDescent invalid_optimizer(
                std::numeric_limits<float>::infinity()
            );
        }
        catch (const std::invalid_argument&) {
            infinity_rejected = true;
        }

        try {
            GradientDescent invalid_optimizer(
                std::numeric_limits<float>::quiet_NaN()
            );
        }
        catch (const std::invalid_argument&) {
            nan_rejected = true;
        }

        check(zero_rejected, "Zero learning rate was accepted");
        check(negative_rejected, "Negative learning rate was accepted");
        check(infinity_rejected, "Infinite learning rate was accepted");
        check(nan_rejected, "NaN learning rate was accepted");

        std::cout << "GradientDescent validation test passed!\n";

        // Test 4: Step zonder berekende gradients
        // Test 4: Step zonder berekende gradients
        Sequential empty_gradient_network;

        Linear layer(
            Tensor({1.0f}, {1, 1}),
            Tensor({0.0f}, {1})
        );

        empty_gradient_network.add(std::move(layer));

        bool missing_gradients_rejected = false;

        try {
            optimizer.step(empty_gradient_network);
        }
        catch (const std::logic_error&) {
            missing_gradients_rejected = true;
        }

        check(
            missing_gradients_rejected,
            "Optimizer accepted missing gradients"
        );

        std::cout << "GradientDescent missing gradients test passed!\n";

        test_non_finite_gradient_preserves_parameters();
        test_later_layer_overflow_preserves_parameters();
        test_empty_network_rejected();
        test_l2_regularization();
        test_l2_disabled_preserves_original_behavior();
        test_l2_lambda_validation();
        test_l1_regularization();
        test_combined_l1_l2_regularization();
        test_l1_lambda_validation();

        std::cout << "L2 regularization tests passed!\n";

        std::cout << "\nAll GradientDescent tests passed!\n";
    }
    catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }

    return 0;
}