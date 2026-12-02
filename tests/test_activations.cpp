
#include "../include/Activations.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_values(
    const Tensor& output,
    const std::vector<float>& expected,
    const char* message
) {
    check(
        output.shape() == std::vector<std::size_t>{expected.size()},
        message
    );

    for (std::size_t i = 0; i < expected.size(); ++i) {
        check(
            std::fabs(output.data()[i] - expected[i]) < 1e-5f,
            message
        );
    }
}

int main() {
    Tensor input(
        {-3.0f, -0.5f, 0.0f, 2.0f, 5.0f},
        {5}
    );

    // ReLU
    Tensor relu_output = relu(input);

    check_values(
        relu_output,
        {0.0f, 0.0f, 0.0f, 2.0f, 5.0f},
        "ReLU produced incorrect values"
    );

    // Leaky ReLU
    Tensor leaky_output = leaky_relu(input);

    check_values(
        leaky_output,
        {-0.03f, -0.005f, 0.0f, 2.0f, 5.0f},
        "Leaky ReLU produced incorrect values"
    );

    // Sigmoid
    Tensor sigmoid_output = sigmoid(input);

    check_values(
        sigmoid_output,
        {
            0.04742587f,
            0.37754067f,
            0.5f,
            0.88079708f,
            0.99330715f
        },
        "Sigmoid produced incorrect values"
    );

    // Tanh
    Tensor tanh_output = tanh_activation(input);

    check_values(
        tanh_output,
        {
            -0.99505475f,
            -0.46211716f,
            0.0f,
            0.96402758f,
            0.99990920f
        },
        "Tanh produced incorrect values"
    );

    // Original input must remain unchanged
    check(
        input.data()[0] == -3.0f,
        "An activation modified the original tensor"
    );

    // Numerical stability of sigmoid
    Tensor extreme_input(
        {-1000.0f, 1000.0f},
        {2}
    );

    Tensor extreme_output = sigmoid(extreme_input);

    check(
        std::isfinite(extreme_output.data()[0]) &&
        std::isfinite(extreme_output.data()[1]),
        "Sigmoid produced non-finite values for extreme inputs"
    );

    check(
        extreme_output.data()[0] >= 0.0f &&
        extreme_output.data()[0] <= 1.0f &&
        extreme_output.data()[1] >= 0.0f &&
        extreme_output.data()[1] <= 1.0f,
        "Sigmoid output is outside the range [0, 1]"
    );

    std::cout << "All Activation tests passed!\n";

    return 0;
}
