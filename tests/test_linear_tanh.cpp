//1-12-2026


#include "../include/LinearTanh.h"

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

    LinearTanh layer(weights, bias);

    // Linear output: [1, -1]
    // Tanh output: ongeveer [0.7615942, -0.7615942]
    Tensor output = layer.forward(input);

    check_near(
        output.data()[0],
        0.7615942f,
        "Forward output 0 incorrect"
    );

    check_near(
        output.data()[1],
        -0.7615942f,
        "Forward output 1 incorrect"
    );

    // Upstream gradients: [2, 3]
    Tensor output_gradients({2, 3}, {1, 2});

    Tensor input_gradients = layer.backward(output_gradients);

    // Tanh derivative: 1 - a * a
    // dZ: ongeveer [0.839949, 1.259923]
    // dX: ongeveer [0.839949, 1.259923]

    check(
        input_gradients.shape() ==
            std::vector<std::size_t>{1, 2},
        "Input gradient shape incorrect"
    );

    check_near(
        input_gradients.data()[0],
        0.8399487f,
        "dX[0] incorrect"
    );

    check_near(
        input_gradients.data()[1],
        1.2599230f,
        "dX[1] incorrect"
    );

    // dW = [[0.839949, 1.259923],
    //       [1.679897, 2.519846]]

    const Tensor& weight_gradients =
        layer.weight_gradients();

    check_near(
        weight_gradients.data()[0],
        0.8399487f,
        "dW[0] incorrect"
    );

    check_near(
        weight_gradients.data()[1],
        1.2599230f,
        "dW[1] incorrect"
    );

    check_near(
        weight_gradients.data()[2],
        1.6798974f,
        "dW[2] incorrect"
    );

    check_near(
        weight_gradients.data()[3],
        2.5198460f,
        "dW[3] incorrect"
    );

    const Tensor& bias_gradients =
        layer.bias_gradients();

    check_near(
        bias_gradients.data()[0],
        0.8399487f,
        "db[0] incorrect"
    );

    check_near(
        bias_gradients.data()[1],
        1.2599230f,
        "db[1] incorrect"
    );

    std::cout << "All LinearTanh backward tests passed!\n";

    return 0;
}
