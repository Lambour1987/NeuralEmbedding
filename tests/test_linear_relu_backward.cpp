//24-11-2026
//7-12-2026


// 24-11-2026
// 07-12-2026

#include "../include/LinearReLu.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_near(float actual, float expected, const char* message)
{
    constexpr float tolerance = 0.0001f;

    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void check_throws_logic_error(Function function, const char* message)
{
    try {
        function();
    }
    catch (const std::logic_error&) {
        return;
    }

    throw std::runtime_error(message);
}

// Berekent de scalar loss voor numerieke gradiënttests.
float calculate_loss(
    const Tensor& input,
    const Tensor& weights,
    const Tensor& bias,
    const Tensor& upstream
)
{
    LinearReLU layer(weights, bias);
    Tensor output = layer.forward(input);

    float loss = 0.0f;

    for (std::size_t i = 0; i < output.size(); ++i) {
        loss += output.data()[i] * upstream.data()[i];
    }

    return loss;
}

void test_numerical_gradients()
{
    constexpr float epsilon = 0.001f;

    Tensor input({0.5f, -0.3f, 0.8f, 0.2f}, {2, 2});
    Tensor weights({0.2f, -0.4f, 0.3f, 0.5f}, {2, 2});
    Tensor bias({0.5f, -0.2f}, {2});
    Tensor upstream({0.7f, -0.5f, 0.3f, 0.8f}, {2, 2});

    LinearReLU layer(weights, bias);

    layer.forward(input);
    Tensor input_gradients = layer.backward(upstream);

    // Input gradients
    for (std::size_t i = 0; i < input.size(); ++i) {
        auto plus = input.data();
        auto minus = input.data();

        plus[i] += epsilon;
        minus[i] -= epsilon;

        Tensor input_plus(plus, input.shape());
        Tensor input_minus(minus, input.shape());

        const float numerical =
            (calculate_loss(input_plus, weights, bias, upstream) -
             calculate_loss(input_minus, weights, bias, upstream))
            / (2.0f * epsilon);

        check_near(input_gradients.data()[i], numerical,
                   "Numerical input gradient incorrect");
    }

    // Weight gradients
    const Tensor& analytical_weights = layer.weight_gradients();

    for (std::size_t i = 0; i < weights.size(); ++i) {
        auto plus = weights.data();
        auto minus = weights.data();

        plus[i] += epsilon;
        minus[i] -= epsilon;

        Tensor weights_plus(plus, weights.shape());
        Tensor weights_minus(minus, weights.shape());

        const float numerical =
            (calculate_loss(input, weights_plus, bias, upstream) -
             calculate_loss(input, weights_minus, bias, upstream))
            / (2.0f * epsilon);

        check_near(analytical_weights.data()[i], numerical,
                   "Numerical weight gradient incorrect");
    }

    // Bias gradients
    const Tensor& analytical_bias = layer.bias_gradients();

    for (std::size_t i = 0; i < bias.size(); ++i) {
        auto plus = bias.data();
        auto minus = bias.data();

        plus[i] += epsilon;
        minus[i] -= epsilon;

        Tensor bias_plus(plus, bias.shape());
        Tensor bias_minus(minus, bias.shape());

        const float numerical =
            (calculate_loss(input, weights, bias_plus, upstream) -
             calculate_loss(input, weights, bias_minus, upstream))
            / (2.0f * epsilon);

        check_near(analytical_bias.data()[i], numerical,
                   "Numerical bias gradient incorrect");
    }
}

void test_cache_invalidation_after_set_parameters()
{
    Tensor input({1, 2}, {1, 2});
    Tensor weights({1, 0, 0, 1}, {2, 2});
    Tensor bias({0, 0}, {2});
    Tensor gradients({1, 1}, {1, 2});

    LinearReLU layer(weights, bias);
    layer.forward(input);

    Tensor new_weights({2, 0, 0, 2}, {2, 2});
    Tensor new_bias({0, 0}, {2});

    layer.set_parameters(new_weights, new_bias);

    check_throws_logic_error(
        [&]() { layer.backward(gradients); },
        "Backward should fail after set_parameters"
    );

    check_throws_logic_error(
        [&]() { layer.linear_output(); },
        "Linear output should be invalidated after set_parameters"
    );

    layer.forward(input);
    layer.backward(gradients);
}

void test_cache_invalidation_after_update_parameters()
{
    Tensor input({1, 2}, {1, 2});
    Tensor weights({1, 0, 0, 1}, {2, 2});
    Tensor bias({0, 0}, {2});
    Tensor gradients({1, 1}, {1, 2});

    LinearReLU layer(weights, bias);

    layer.forward(input);
    layer.backward(gradients);

    layer.update_parameters(0.1f);

    check_throws_logic_error(
        [&]() { layer.backward(gradients); },
        "Backward should fail after update_parameters"
    );

    check_throws_logic_error(
        [&]() { layer.linear_output(); },
        "Linear output should be invalidated after update_parameters"
    );

    layer.forward(input);
    layer.backward(gradients);
}

void test_cache_preserved_after_failed_forward()
{
    Tensor input({1, 2}, {1, 2});
    Tensor weights({1, 0, 0, 1}, {2, 2});
    Tensor bias({0, 0}, {2});
    Tensor gradients({2, 3}, {1, 2});

    LinearReLU layer(weights, bias);

    // Eerst een geldige forward-pass.
    layer.forward(input);

    // Deze input heeft een ongeldige feature-dimensie.
    Tensor invalid_input({1, 2, 3}, {1, 3});

    bool exception_thrown = false;

    try {
        layer.forward(invalid_input);
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    check(
        exception_thrown,
        "Invalid forward input should throw invalid_argument"
    );

    // Backward moet nog steeds de oorspronkelijke cache gebruiken.
    Tensor input_gradients = layer.backward(gradients);

    check_near(
        input_gradients.data()[0],
        2.0f,
        "Input gradient after failed forward is incorrect"
    );

    check_near(
        input_gradients.data()[1],
        3.0f,
        "Input gradient after failed forward is incorrect"
    );
}

int main()
{
    // Input: [1, 2]
    Tensor input({1, 2}, {1, 2});

    // Identiteitsmatrix als gewichten.
    Tensor weights({1, 0, 0, 1}, {2, 2});
    Tensor bias({0, -3}, {2});

    LinearReLU layer(weights, bias);

    // Linear output: [1, -1]
    // ReLU output:    [1,  0]
    Tensor output = layer.forward(input);

    check_near(output.data()[0], 1, "Forward output 0 incorrect");
    check_near(output.data()[1], 0, "Forward output 1 incorrect");

    // Upstream gradients: [2, 3]
    Tensor output_gradients({2, 3}, {1, 2});

    Tensor input_gradients = layer.backward(output_gradients);

    check(
        input_gradients.shape() == std::vector<std::size_t>{1, 2},
        "Input gradient shape incorrect"
    );

    check_near(input_gradients.data()[0], 2, "dX[0] incorrect");
    check_near(input_gradients.data()[1], 0, "dX[1] incorrect");

    const Tensor& weight_gradients = layer.weight_gradients();

    check_near(weight_gradients.data()[0], 2, "dW[0] incorrect");
    check_near(weight_gradients.data()[1], 0, "dW[1] incorrect");
    check_near(weight_gradients.data()[2], 4, "dW[2] incorrect");
    check_near(weight_gradients.data()[3], 0, "dW[3] incorrect");

    const Tensor& bias_gradients = layer.bias_gradients();

    check_near(bias_gradients.data()[0], 2, "db[0] incorrect");
    check_near(bias_gradients.data()[1], 0, "db[1] incorrect");

    test_numerical_gradients();
    test_cache_invalidation_after_set_parameters();
    test_cache_invalidation_after_update_parameters();
    test_cache_preserved_after_failed_forward();

    std::cout << "All LinearReLU backward tests passed!\n";

    return 0;
}
