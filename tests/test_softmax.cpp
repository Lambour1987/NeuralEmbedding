//2-12-2026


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

void check_close(
    float actual,
    float expected,
    const char* message
) {
    check(
        std::fabs(actual - expected) < 1e-5f,
        message
    );
}

void check_row_sum(
    const Tensor& output,
    std::size_t row,
    std::size_t columns
) {
    float sum = 0.0f;

    for (std::size_t column = 0; column < columns; ++column) {
        const float value = output.data()[row * columns + column];

        check(
            std::isfinite(value) &&
            value >= 0.0f &&
            value <= 1.0f,
            "Softmax produced an invalid probability"
        );

        sum += value;
    }

    check_close(
        sum,
        1.0f,
        "Softmax row probabilities do not sum to 1"
    );
}

int main() {
    // 1D Softmax
    Tensor input({2.0f, 1.0f, 0.0f}, {3});

    Tensor output = softmax(input);

    check(
        output.shape() == std::vector<std::size_t>{3},
        "Softmax produced incorrect 1D shape"
    );

    check_close(
        output.data()[0], 0.66524096f,
        "Incorrect first 1D Softmax value"
    );

    check_close(
        output.data()[1], 0.24472847f,
        "Incorrect second 1D Softmax value"
    );

    check_close(
        output.data()[2], 0.09003057f,
        "Incorrect third 1D Softmax value"
    );

    check_row_sum(output, 0, 3);

    // 2D Softmax: each row is calculated independently
    Tensor batch(
        {
            2.0f, 1.0f, 0.0f,
            1.0f, 3.0f, 2.0f
        },
        {2, 3}
    );

    Tensor batch_output = softmax(batch);

    check(
        batch_output.shape() == std::vector<std::size_t>{2, 3},
        "Softmax produced incorrect 2D shape"
    );

    check_row_sum(batch_output, 0, 3);
    check_row_sum(batch_output, 1, 3);

    check_close(
        batch_output.data()[0], 0.66524096f,
        "Incorrect first batch row"
    );

    check_close(
        batch_output.data()[3], 0.09003057f,
        "Softmax did not calculate rows independently"
    );

    // Numerical stability with extreme values
    Tensor extreme_input(
        {1000.0f, 1001.0f, 999.0f},
        {3}
    );

    Tensor extreme_output = softmax(extreme_input);

    check_row_sum(extreme_output, 0, 3);

    check_close(
        extreme_output.data()[0], 0.24472847f,
        "Softmax is not numerically stable"
    );

    // Original input must remain unchanged
    check(
        input.data()[0] == 2.0f,
        "Softmax modified the original tensor"
    );

    std::cout << "All Softmax tests passed!\n";

    return 0;
}
