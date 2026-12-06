//2-12-2026


#include "Tensor.h"
#include "Loss.h"
#include "Activations.h"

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

float softmax_cross_entropy_from_logits(
    const Tensor& logits,
    const Tensor& targets
) {
    Tensor probabilities = softmax(logits);

    return cross_entropy(
        probabilities,
        targets
    );
}


float numerical_gradient_wrt_logits(
    const Tensor& logits,
    const Tensor& targets,
    std::size_t index,
    float epsilon = 1e-2f
) {
    std::vector<float> plus_data = logits.data();
    std::vector<float> minus_data = logits.data();

    plus_data[index] += epsilon;
    minus_data[index] -= epsilon;

    Tensor plus_logits(plus_data, logits.shape());
    Tensor minus_logits(minus_data, logits.shape());

    const float plus_loss =
        softmax_cross_entropy_from_logits(plus_logits, targets);

    const float minus_loss =
        softmax_cross_entropy_from_logits(minus_logits, targets);

    return (plus_loss - minus_loss) / (2.0f * epsilon);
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
void test_gradient_wrt_logits()
{
    // Test 23: Softmax Cross Entropy gradient check

    Tensor logits(
        {0.2f, -0.4f, 0.7f},
        {3}
    );

    Tensor targets(
        {0.0f, 0.0f, 1.0f},
        {3}
    );

    // Eerst de echte Softmax uitvoeren.
    Tensor probabilities = softmax(logits);

    // Analytische gradient ten opzichte van de logits.
    Tensor analytical_gradient =
        softmax_cross_entropy_backward(
            probabilities,
            targets
        );

    // Vergelijk iedere analytische gradient met de numerieke.
    for (std::size_t i = 0; i < logits.size(); ++i) {

        const float numerical_gradient =
            numerical_gradient_wrt_logits(
                logits,
                targets,
                i
            );

        const float analytical =
            analytical_gradient.data()[i];

        const float difference =
            std::fabs(analytical - numerical_gradient);

        if (difference >= 1e-4f) {
            throw std::runtime_error(
                "Softmax Cross Entropy gradient check failed at index " +
                std::to_string(i) +
                ". Analytical: " + std::to_string(analytical) +
                ", numerical: " + std::to_string(numerical_gradient) +
                ", difference: " + std::to_string(difference)
            );
        }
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
        test_gradient_wrt_logits();

        std::cout << "All Softmax Cross-Entropy tests passed!\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
