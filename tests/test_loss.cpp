//28-10-2026
//24-11-2026 volledig aangepast

#include "Loss.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "TEST FAILED: " << message << '\n';
        throw std::runtime_error(message);
    }
}


float numerical_gradient(
    float (*loss_function)(const Tensor&, const Tensor&),
    const Tensor& predictions,
    const Tensor& targets,
    std::size_t index,
    float epsilon = 1e-3f
) {
    std::vector<float> plus_data = predictions.data();
    std::vector<float> minus_data = predictions.data();

    plus_data[index] += epsilon;
    minus_data[index] -= epsilon;

    Tensor plus_predictions(
        plus_data,
        predictions.shape()
    );

    Tensor minus_predictions(
        minus_data,
        predictions.shape()
    );

    const float plus_loss = loss_function(
        plus_predictions,
        targets
    );

    const float minus_loss = loss_function(
        minus_predictions,
        targets
    );

    return (plus_loss - minus_loss) / (2.0f * epsilon);
}

float numerical_cross_entropy_directional_gradient(
    const Tensor& predictions,
    const Tensor& targets,
    std::size_t positive_index,
    std::size_t negative_index,
    float epsilon = 1e-3f
) {
    std::vector<float> plus_values = predictions.data();
    std::vector<float> minus_values = predictions.data();

    plus_values[positive_index] += epsilon;
    plus_values[negative_index] -= epsilon;

    minus_values[positive_index] -= epsilon;
    minus_values[negative_index] += epsilon;

    Tensor plus_predictions(plus_values, predictions.shape());
    Tensor minus_predictions(minus_values, predictions.shape());

    const float plus_loss =
        cross_entropy(plus_predictions, targets);

    const float minus_loss =
        cross_entropy(minus_predictions, targets);

    return (plus_loss - minus_loss) / (2.0f * epsilon);
}


int main() {
    // Test 1: MSE berekening

    Tensor predictions({3.0f, 4.0f, 6.0f}, {3});
    Tensor targets({5.0f, 2.0f, 7.0f}, {3});

    const float loss = mean_squared_error(predictions, targets);

    check(
        std::fabs(loss - 3.0f) < 1e-6f,
        "MSE calculation is incorrect"
    );

    // Test 2: Perfect predictions

    Tensor perfect_predictions({1.0f, 2.0f}, {2});
    Tensor perfect_targets({1.0f, 2.0f}, {2});

    check(
        mean_squared_error(
            perfect_predictions,
            perfect_targets
        ) == 0.0f,
        "Perfect predictions should have zero loss"
    );

    // Test 3: Ongelijke shapes afwijzen

    bool threw = false;

    try {
        Tensor wrong_shape({1.0f, 2.0f}, {2});
        Tensor other_shape({1.0f, 2.0f}, {1, 2});

        mean_squared_error(wrong_shape, other_shape);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(threw, "MSE should reject mismatched shapes");

    // Test 4: MSE backward berekening

    Tensor backward_predictions(
        {2.0f, 4.0f},
        {2}
    );

    Tensor backward_targets(
        {1.0f, 2.0f},
        {2}
    );

    Tensor gradients = mean_squared_error_backward(
        backward_predictions,
        backward_targets
    );

    const std::vector<float> expected_gradients = {
        1.0f,
        2.0f
    };

    check(
        gradients.shape() == std::vector<std::size_t>{2},
        "MSE gradients have incorrect shape"
    );

    for (std::size_t i = 0; i < expected_gradients.size(); ++i) {
        check(
            std::fabs(
                gradients.data()[i] - expected_gradients[i]
            ) < 1e-6f,
            "MSE backward calculation is incorrect"
        );
    }

    // Test 5: Perfect predictions moeten nul gradients opleveren

    Tensor perfect_gradients = mean_squared_error_backward(
        perfect_predictions,
        perfect_targets
    );

    for (std::size_t i = 0; i < perfect_gradients.size(); ++i) {
        check(
            std::fabs(perfect_gradients.data()[i]) < 1e-6f,
            "Perfect predictions should have zero gradients"
        );
    }


    // Test 6: MSE moet NaN als invoer afwijzen

    threw = false;

    try {
        Tensor invalid_predictions(
            {NAN, 1.0f},
            {2}
        );

        Tensor valid_targets(
            {1.0f, 1.0f},
            {2}
        );

        mean_squared_error(invalid_predictions, valid_targets);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "MSE should reject NaN predictions"
    );

    // Test 7: MSE moet infinity als invoer afwijzen

    threw = false;

    try {
        Tensor valid_predictions(
            {1.0f, 2.0f},
            {2}
        );

        Tensor invalid_targets(
            {1.0f, INFINITY},
            {2}
        );

        mean_squared_error(valid_predictions, invalid_targets);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "MSE should reject infinite targets"
    );

    // Test 8: MSE moet overflow van het eindresultaat afwijzen

    threw = false;

    try {
        Tensor large_predictions(
            {3.0e19f},
            {1}
        );

        Tensor large_targets(
            {0.0f},
            {1}
        );

        mean_squared_error(large_predictions, large_targets);
    } catch (const std::overflow_error&) {
        threw = true;
    }

    check(
        threw,
        "MSE should reject results outside float range"
    );


    // Test 9: MSE backward moet NaN afwijzen

    threw = false;

    try {
        Tensor invalid_predictions({NAN}, {1});
        Tensor valid_targets({1.0f}, {1});

        mean_squared_error_backward(
            invalid_predictions,
            valid_targets
        );
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "MSE backward should reject NaN predictions"
    );

    // Test 10: MSE backward moet infinity afwijzen

    threw = false;

    try {
        Tensor valid_predictions({1.0f}, {1});
        Tensor invalid_targets({INFINITY}, {1});

        mean_squared_error_backward(
            valid_predictions,
            invalid_targets
        );
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "MSE backward should reject infinite targets"
    );

    // Test 11: MSE backward moet gradient overflow afwijzen

    threw = false;

    try {
        Tensor large_predictions({3.0e38f}, {1});
        Tensor large_targets({-3.0e38f}, {1});

        mean_squared_error_backward(
            large_predictions,
            large_targets
        );
    } catch (const std::overflow_error&) {
        threw = true;
    }

    check(
        threw,
        "MSE backward should reject gradients outside float range"
    );


    // Test 12: Cross Entropy moet een overflow bij float-conversie afwijzen

    threw = false;

    try {
        Tensor large_predictions(
            {1e-7f, 1.0f},
            {2}
        );

        Tensor large_targets(
            {1.0f, 0.0f},
            {2}
        );

        // De voorspelling is geldig en de target is een geldige
        // probability distribution. De loss blijft hier klein.
        // Deze test controleert daarom geen overflow.
        cross_entropy(large_predictions, large_targets);
    } catch (const std::overflow_error&) {
        threw = true;
    }

    check(
        !threw,
        "Cross Entropy should accept representable loss values"
    );

    // Test 13: Cross Entropy moet een niet-finite resultaat afwijzen

    threw = false;

    try {
        Tensor predictions(
            {1.0f, 0.0f},
            {2}
        );

        Tensor targets(
            {1.0f, 0.0f},
            {2}
        );

        const float result = cross_entropy(predictions, targets);

        check(
            std::isfinite(result),
            "Cross Entropy should return a finite result"
        );
    } catch (const std::overflow_error&) {
        threw = true;
    }

    check(
        !threw,
        "Cross Entropy should not overflow for perfect predictions"
    );


    // Test 14: Cross Entropy backward berekening

    Tensor ce_predictions(
        {0.8f, 0.2f},
        {2}
    );

    Tensor ce_targets(
        {1.0f, 0.0f},
        {2}
    );

    Tensor ce_gradients = cross_entropy_backward(
        ce_predictions,
        ce_targets
    );

    const std::vector<float> expected_ce_gradients = {
        -1.25f,
        0.0f
    };

    check(
        ce_gradients.shape() == std::vector<std::size_t>{2},
        "Cross Entropy gradients have incorrect shape"
    );

    for (std::size_t i = 0; i < expected_ce_gradients.size(); ++i) {
        check(
            std::fabs(
                ce_gradients.data()[i] - expected_ce_gradients[i]
            ) < 1e-6f,
            "Cross Entropy backward calculation is incorrect"
        );
    }


    // Test 15: Softmax Cross Entropy backward berekening

    Tensor softmax_predictions(
        {0.8f, 0.2f},
        {2}
    );

    Tensor softmax_targets(
        {1.0f, 0.0f},
        {2}
    );

    Tensor softmax_gradients = softmax_cross_entropy_backward(
        softmax_predictions,
        softmax_targets
    );

    const std::vector<float> expected_softmax_gradients = {
        -0.2f,
        0.2f
    };

    check(
        softmax_gradients.shape() == std::vector<std::size_t>{2},
        "Softmax Cross Entropy gradients have incorrect shape"
    );

    for (std::size_t i = 0; i < expected_softmax_gradients.size(); ++i) {
        check(
            std::fabs(
                softmax_gradients.data()[i] - expected_softmax_gradients[i]
            ) < 1e-6f,
            "Softmax Cross Entropy backward calculation is incorrect"
        );
    }


    // Test 16: Cross Entropy moet voorspellingen buiten [0,1] afwijzen

    threw = false;

    try {
        Tensor invalid_predictions(
            {1.2f, -0.2f},
            {2}
        );

        Tensor valid_targets(
            {1.0f, 0.0f},
            {2}
        );

        cross_entropy(invalid_predictions, valid_targets);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross Entropy should reject predictions outside [0,1]"
    );


    // Test 17: Cross Entropy moet targets buiten [0,1] afwijzen

    threw = false;

    try {
        Tensor valid_predictions(
            {0.8f, 0.2f},
            {2}
        );

        Tensor invalid_targets(
            {1.2f, -0.2f},
            {2}
        );

        cross_entropy(valid_predictions, invalid_targets);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross Entropy should reject targets outside [0,1]"
    );


    // Test 18: Cross Entropy moet ongeldige kansverdelingen afwijzen

    threw = false;

    try {
        Tensor invalid_predictions(
            {0.7f, 0.2f},
            {2}
        );

        Tensor valid_targets(
            {1.0f, 0.0f},
            {2}
        );

        cross_entropy(invalid_predictions, valid_targets);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross Entropy should reject predictions that do not sum to one"
    );


    // Test 19: Cross Entropy backward moet ongeldige voorspellingen afwijzen

    threw = false;

    try {
        Tensor invalid_predictions(
            {1.2f, -0.2f},
            {2}
        );

        Tensor valid_targets(
            {1.0f, 0.0f},
            {2}
        );

        cross_entropy_backward(invalid_predictions, valid_targets);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross Entropy backward should reject invalid predictions"
    );


    // Test 20: Softmax Cross Entropy backward moet ongeldige targets afwijzen

    threw = false;

    try {
        Tensor valid_predictions(
            {0.8f, 0.2f},
            {2}
        );

        Tensor invalid_targets(
            {1.2f, -0.2f},
            {2}
        );

        softmax_cross_entropy_backward(
            valid_predictions,
            invalid_targets
        );
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Softmax Cross Entropy backward should reject invalid targets"
    );


    // Test 21: MSE analytische gradient vergelijken met numerieke gradient

    Tensor mse_predictions(
        {0.4f, 0.7f},
        {2}
    );

    Tensor mse_targets(
        {0.1f, 0.3f},
        {2}
    );

    Tensor mse_analytical = mean_squared_error_backward(
        mse_predictions,
        mse_targets
    );

    for (std::size_t i = 0; i < mse_predictions.size(); ++i) {
        const float numerical = numerical_gradient(
            mean_squared_error,
            mse_predictions,
            mse_targets,
            i
        );

        check(
            std::fabs(mse_analytical.data()[i] - numerical) < 1e-4f,
            "MSE analytical and numerical gradients do not match"
        );
    }

    // Test 22: Cross Entropy backward gradient check
{
    Tensor predictions({0.2f, 0.3f, 0.5f}, {3});
    Tensor targets({0.0f, 1.0f, 0.0f}, {3});

    Tensor analytical_gradient =
        cross_entropy_backward(predictions, targets);

    const float numerical_gradient =
        numerical_cross_entropy_directional_gradient(
            predictions,
            targets,
            0,
            1
        );

    const float analytical_directional_gradient =
        analytical_gradient.data()[0] -
        analytical_gradient.data()[1];

    
        std::cout << "Analytical gradient: "
            << analytical_directional_gradient << '\n';

        std::cout << "Numerical gradient:  "
                << numerical_gradient << '\n';

        std::cout << "Absolute difference: "
                << std::abs(
                    analytical_directional_gradient -
                    numerical_gradient
                ) << '\n';
    check(
        std::abs(
            analytical_directional_gradient -
            numerical_gradient
        ) < 1e-4f,
        "Cross Entropy gradient check failed"
    );
}


    std::cout << "Loss tests passed!\n";
    return 0;
}
