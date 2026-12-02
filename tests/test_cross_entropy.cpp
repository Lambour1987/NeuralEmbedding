//2-12-2026


#include "Tensor.h"
#include "Loss.h"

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

int main() {
    // Test 1: Cross-Entropy for one example
    Tensor predictions(
        {0.7f, 0.2f, 0.1f},
        {3}
    );

    Tensor targets(
        {1.0f, 0.0f, 0.0f},
        {3}
    );

    check_close(
        cross_entropy(predictions, targets),
        -std::log(0.7f),
        "Cross-Entropy calculation is incorrect"
    );

    // Test 2: Perfect predictions
    Tensor perfect_predictions(
        {1.0f, 0.0f, 0.0f},
        {3}
    );

    check_close(
        cross_entropy(perfect_predictions, targets),
        0.0f,
        "Perfect predictions should have zero loss"
    );

    // Test 3: Batch calculation
    Tensor batch_predictions(
        {
            0.8f, 0.1f, 0.1f,
            0.2f, 0.7f, 0.1f
        },
        {2, 3}
    );

    Tensor batch_targets(
        {
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f
        },
        {2, 3}
    );

    const float expected_batch_loss =
        (-std::log(0.8f) - std::log(0.7f)) / 2.0f;

    check_close(
        cross_entropy(batch_predictions, batch_targets),
        expected_batch_loss,
        "Batch Cross-Entropy calculation is incorrect"
    );

    // Test 4: Backward calculation
    Tensor gradients = cross_entropy_backward(
        predictions,
        targets
    );

    check(
        gradients.shape() == predictions.shape(),
        "Cross-Entropy gradients have incorrect shape"
    );

    check_close(
        gradients.data()[0],
        -1.0f / 0.7f,
        "Incorrect first Cross-Entropy gradient"
    );

    check_close(
        gradients.data()[1],
        0.0f,
        "Incorrect second Cross-Entropy gradient"
    );

    // Test 5: Batch gradients are averaged
    Tensor batch_gradients = cross_entropy_backward(
        batch_predictions,
        batch_targets
    );

    check_close(
        batch_gradients.data()[0],
        -1.0f / (2.0f * 0.8f),
        "Incorrect first batch gradient"
    );

    check_close(
        batch_gradients.data()[4],
        -1.0f / (2.0f * 0.7f),
        "Incorrect second batch gradient"
    );

    // Test 6: Numerical stability for zero probability
    Tensor zero_prediction(
        {0.0f, 1.0f},
        {2}
    );

    Tensor zero_target(
        {1.0f, 0.0f},
        {2}
    );

    const float zero_loss = cross_entropy(
        zero_prediction,
        zero_target
    );

    check(
        std::isfinite(zero_loss),
        "Cross-Entropy produced a non-finite loss"
    );

    // Test 7: Reject mismatched shapes
    bool threw = false;

    try {
        Tensor wrong_targets({1.0f, 0.0f}, {2});
        cross_entropy(predictions, wrong_targets);
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross-Entropy should reject mismatched shapes"
    );

    // Test 8: Reject invalid probability distributions
    threw = false;

    try {
        Tensor invalid({0.5f, 0.5f, 0.5f}, {3});
        cross_entropy(invalid, targets);
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross-Entropy should reject invalid probability sums"
    );

    std::cout << "All Cross-Entropy tests passed!\n";

    return 0;
}
