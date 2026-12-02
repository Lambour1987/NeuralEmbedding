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

    std::cout << "All LinearSigmoid backward tests passed!\n";

    return 0;
}
