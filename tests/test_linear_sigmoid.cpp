//1-12-2026


#include "../include/LinearSigmoid.h"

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

void check_near(
    float actual,
    float expected,
    const char* message
)
{
    constexpr float tolerance = 0.0001f;

    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(message);
    }
}


float calculate_loss(
    const Tensor& input,
    const Tensor& weights,
    const Tensor& bias,
    const Tensor& upstream
)
{
    LinearSigmoid layer(weights, bias);
    Tensor output = layer.forward(input);

    float loss = 0.0f;

    for (std::size_t i = 0; i < output.size(); ++i) {
        loss += output.data()[i] * upstream.data()[i];
    }

    return loss;
}

float numerical_gradient(
    float original_value,
    float epsilon,
    const auto& calculate_plus,
    const auto& calculate_minus
)
{
    (void)original_value;

    return (calculate_plus() - calculate_minus())
        / (2.0f * epsilon);
}


void test_numerical_gradients()
{
    constexpr float epsilon = 0.001f;
    constexpr float tolerance = 0.0001f;

    Tensor input(
        {0.5f, -0.3f, 0.8f, 0.2f},
        {2, 2}
    );

    Tensor weights(
        {0.2f, -0.4f, 0.3f, 0.5f},
        {2, 2}
    );

    Tensor bias(
        {0.1f, -0.2f},
        {2}
    );

    Tensor upstream(
        {0.7f, -0.5f, 0.3f, 0.8f},
        {2, 2}
    );

    LinearSigmoid layer(weights, bias);

    layer.forward(input);
    Tensor input_gradients = layer.backward(upstream);

    const auto loss = [&]() {
        return calculate_loss(input, weights, bias, upstream);
    };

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

        check_near(
            input_gradients.data()[i],
            numerical,
            "Numerical input gradient incorrect"
        );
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

        check_near(
            analytical_weights.data()[i],
            numerical,
            "Numerical weight gradient incorrect"
        );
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

        check_near(
            analytical_bias.data()[i],
            numerical,
            "Numerical bias gradient incorrect"
        );
    }

    std::cout << "Numerical Sigmoid gradient tests passed!\n";
}


int main()
{
    // Input: [1, 2]
    Tensor input({1, 2}, {1, 2});

    // Identiteitsmatrix als gewichten.
    Tensor weights({1, 0, 0, 1}, {2, 2});

    Tensor bias({0, -3}, {2});

    LinearSigmoid layer(weights, bias);

    // Linear output: [1, -1]
    // Sigmoid output: ongeveer [0.731059, 0.268941]
    Tensor output = layer.forward(input);

    check_near(
        output.data()[0],
        0.7310586f,
        "Forward output 0 incorrect"
    );

    check_near(
        output.data()[1],
        0.2689414f,
        "Forward output 1 incorrect"
    );

    // Upstream gradients: [2, 3]
    Tensor output_gradients({2, 3}, {1, 2});

    Tensor input_gradients = layer.backward(output_gradients);

    // Sigmoid derivative: a * (1 - a)
    // dZ: ongeveer [0.393224, 0.589836]
    // dX: ongeveer [0.393224, 0.589836]

    check(
        input_gradients.shape() ==
            std::vector<std::size_t>{1, 2},
        "Input gradient shape incorrect"
    );

    check_near(
        input_gradients.data()[0],
        0.3932239f,
        "dX[0] incorrect"
    );

    check_near(
        input_gradients.data()[1],
        0.5898358f,
        "dX[1] incorrect"
    );

    // dW = [[0.393224, 0.589836],
    //       [0.786448, 1.179672]]

    const Tensor& weight_gradients =
        layer.weight_gradients();

    check_near(
        weight_gradients.data()[0],
        0.3932239f,
        "dW[0] incorrect"
    );

    check_near(
        weight_gradients.data()[1],
        0.5898358f,
        "dW[1] incorrect"
    );

    check_near(
        weight_gradients.data()[2],
        0.7864478f,
        "dW[2] incorrect"
    );

    check_near(
        weight_gradients.data()[3],
        1.1796716f,
        "dW[3] incorrect"
    );

    const Tensor& bias_gradients =
        layer.bias_gradients();

    check_near(
        bias_gradients.data()[0],
        0.3932239f,
        "db[0] incorrect"
    );

    check_near(
        bias_gradients.data()[1],
        0.5898358f,
        "db[1] incorrect"
    );

    test_numerical_gradients();
    std::cout << "All LinearSigmoid backward tests passed!\n";

    return 0;
}
