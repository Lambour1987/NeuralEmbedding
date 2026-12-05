//2-12-2026


#include "Tensor.h"
#include "Loss.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>

void expect_near(float actual, float expected, float tolerance = 1e-5f)
{
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(
            "Expected " + std::to_string(expected) +
            ", got " + std::to_string(actual)
        );
    }
}

void test_single_sample()
{
    Tensor predictions(
        {0.7f, 0.2f, 0.1f},
        {3}
    );

    Tensor targets(
        {1.0f, 0.0f, 0.0f},
        {3}
    );

    Tensor gradients =
        softmax_cross_entropy_backward(predictions, targets);

    expect_near(gradients.data()[0], -0.3f);
    expect_near(gradients.data()[1], 0.2f);
    expect_near(gradients.data()[2], 0.1f);
}

void test_batch()
{
    Tensor predictions(
        {
            0.8f, 0.1f, 0.1f,
            0.2f, 0.7f, 0.1f
        },
        {2, 3}
    );

    Tensor targets(
        {
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f
        },
        {2, 3}
    );

    Tensor gradients =
        softmax_cross_entropy_backward(predictions, targets);

    expect_near(gradients.data()[0], -0.1f);
    expect_near(gradients.data()[1], 0.05f);
    expect_near(gradients.data()[2], 0.05f);

    expect_near(gradients.data()[3], 0.1f);
    expect_near(gradients.data()[4], -0.15f);
    expect_near(gradients.data()[5], 0.05f);
}

void test_invalid_probabilities()
{
    Tensor predictions(
        {0.5f, 0.5f, 0.5f},
        {3}
    );

    Tensor targets(
        {1.0f, 0.0f, 0.0f},
        {3}
    );

    bool threw = false;

    try {
        softmax_cross_entropy_backward(predictions, targets);
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    if (!threw) {
        throw std::runtime_error(
            "Expected invalid probabilities to be rejected"
        );
    }
}


void test_backward_rejects_invalid_probability_sums()
{
    Tensor predictions(
        {0.5f, 0.5f, 0.5f},
        {3}
    );

    Tensor targets(
        {1.0f, 0.0f, 0.0f},
        {3}
    );

    bool threw = false;

    try {
        cross_entropy_backward(predictions, targets);
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    if (!threw) {
    throw std::runtime_error(
        "Cross-Entropy backward should reject invalid probability sums"
    );
}
}

void test_backward_rejects_invalid_target_sums()
{
    Tensor predictions(
        {0.7f, 0.2f, 0.1f},
        {3}
    );

    Tensor targets(
        {0.5f, 0.5f, 0.5f},
        {3}
    );

    bool threw = false;

    try {
        cross_entropy_backward(predictions, targets);
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    if (!threw) {
    throw std::runtime_error(
        "Cross-Entropy backward should reject invalid target sums"
    );
}
}


int main()
{
    try {
        test_single_sample();
        test_batch();
        test_invalid_probabilities();
        test_backward_rejects_invalid_probability_sums();
        test_backward_rejects_invalid_target_sums();

        std::cout << "All Softmax Cross-Entropy tests passed!\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
