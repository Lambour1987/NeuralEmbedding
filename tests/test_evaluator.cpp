//27-11-26
//3-12-26



#include "Evaluator.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <limits>

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Sequential create_test_network() {
    Sequential network;

    network.add(
        Linear(
            Tensor({2.0f}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    return network;
}

Sequential create_classification_test_network() {
    Sequential network;

    // Dit netwerk voorspelt altijd klasse 0.
    network.add(
        Linear(
            Tensor({0.0f, 0.0f}, {1, 2}),
            Tensor({1.0f, 0.0f}, {2})
        )
    );

    return network;
}

Sequential create_three_class_network() {
    Sequential network;

    network.add(
        Linear(
            Tensor({
                1.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f
            }, {3, 3}),
            Tensor({0.0f, 0.0f, 0.0f}, {3})
        )
    );

    return network;
}

Sequential create_nan_network() {
    Sequential network;

    const float nan =
        std::numeric_limits<float>::quiet_NaN();

    network.add(
        Linear(
            Tensor({nan}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    return network;
}

    Sequential create_inf_network() {
        Sequential network;

        const float inf =
            std::numeric_limits<float>::infinity();

        network.add(
            Linear(
                Tensor({inf}, {1, 1}),
                Tensor({0.0f}, {1})
            )
        );

        return network;
    }

 Sequential create_large_output_network(float weight) {
    Sequential network;

    network.add(
        Linear(
            Tensor({weight}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    return network;
    }

int main() {
    Evaluator evaluator;
    Sequential network = create_test_network();

    const std::vector<Tensor> inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    // Test 1: MSE = 2.5
    const float mse = evaluator.evaluate_mse(
        network, inputs, targets
    );

    check(
        std::fabs(mse - 2.5f) < 1e-6f,
        "Incorrect MSE"
    );

    // Test 2: MAE = 1.5
    const float mae = evaluator.evaluate_mae(
        network, inputs, targets
    );

    check(
        std::fabs(mae - 1.5f) < 1e-6f,
        "Incorrect MAE"
    );

    // Test 3: RMSE = sqrt(2.5)
    const float rmse = evaluator.evaluate_rmse(
        network, inputs, targets
    );

    check(
        std::fabs(rmse - std::sqrt(2.5f)) < 1e-6f,
        "Incorrect RMSE"
    );

    // Test 4: Lege dataset afwijzen.
    bool threw = false;

    try {
        evaluator.evaluate_mse(
            network,
            {},
            {}
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(threw, "Empty dataset should be rejected");

    // Test 5: Verschillende datasetgroottes afwijzen.
    threw = false;

    try {
        evaluator.evaluate_mse(
            network,
            inputs,
            {Tensor({1.0f}, {1, 1})}
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(threw, "Mismatched dataset sizes should be rejected");

    // Test 6: Leeg netwerk afwijzen.
    threw = false;

    try {
        Sequential empty_network;

        evaluator.evaluate_mse(
            empty_network,
            inputs,
            targets
        );
    }
    catch (const std::logic_error&) {
        threw = true;
    }

    check(threw, "Empty network should be rejected");

    // Test 7: Evaluatie verandert geen netwerkparameters.
    const Tensor prediction_before = network.forward(inputs[0]);

    evaluator.evaluate_mse(network, inputs, targets);

    const Tensor prediction_after = network.forward(inputs[0]);

    check(
        std::fabs(
            prediction_before.data()[0] -
            prediction_after.data()[0]
        ) < 1e-6f,
        "Evaluation should not change network predictions"
    );

    // Classification tests.
    Sequential classification_network =
        create_classification_test_network();

    const std::vector<Tensor> classification_inputs = {
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1})
    };

    const std::vector<Tensor> classification_targets = {
        Tensor({1.0f, 0.0f}, {1, 2}),
        Tensor({0.0f, 1.0f}, {1, 2})
    };

    // Test 8: Accuracy = 0.5.
    const float accuracy = evaluator.evaluate_accuracy(
        classification_network,
        classification_inputs,
        classification_targets
    );

    check(
        std::fabs(accuracy - 0.5f) < 1e-6f,
        "Incorrect classification accuracy"
    );

    // Test 9: Confusion Matrix.
    const auto matrix = evaluator.evaluate_confusion_matrix(
        classification_network,
        classification_inputs,
        classification_targets,
        2
    );

    check(
        matrix[0][0] == 1 &&
        matrix[0][1] == 0 &&
        matrix[1][0] == 1 &&
        matrix[1][1] == 0,
        "Incorrect confusion matrix"
    );

    // Test 10: Ongeldig aantal klassen.
    threw = false;

    try {
        evaluator.evaluate_confusion_matrix(
            classification_network,
            classification_inputs,
            classification_targets,
            0
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(threw, "Zero classes should be rejected");

    // Test 11: Classificatie met drie klassen.

    Sequential three_class_network =
        create_three_class_network();

    const std::vector<Tensor> three_class_inputs = {
        Tensor({1.0f, 0.0f, 0.0f}, {1, 3}),
        Tensor({0.0f, 1.0f, 0.0f}, {1, 3}),
        Tensor({0.0f, 0.0f, 1.0f}, {1, 3})
    };

    const std::vector<Tensor> three_class_targets = {
        Tensor({1.0f, 0.0f, 0.0f}, {1, 3}),
        Tensor({0.0f, 1.0f, 0.0f}, {1, 3}),
        Tensor({0.0f, 0.0f, 1.0f}, {1, 3})
    };

    const float three_class_accuracy =
        evaluator.evaluate_accuracy(
            three_class_network,
            three_class_inputs,
            three_class_targets
        );

    check(
        std::fabs(three_class_accuracy - 1.0f) < 1e-6f,
        "Three-class accuracy should be 1.0"
    );

    const auto three_class_matrix =
        evaluator.evaluate_confusion_matrix(
            three_class_network,
            three_class_inputs,
            three_class_targets,
            3
        );

        check(
        three_class_matrix[0][0] == 1 &&
        three_class_matrix[0][1] == 0 &&
        three_class_matrix[0][2] == 0 &&

        three_class_matrix[1][0] == 0 &&
        three_class_matrix[1][1] == 1 &&
        three_class_matrix[1][2] == 0 &&

        three_class_matrix[2][0] == 0 &&
        three_class_matrix[2][1] == 0 &&
        three_class_matrix[2][2] == 1,

        "Incorrect three-class confusion matrix"
    );

    // Test 12: Ongeldige one-hot target afwijzen.

    threw = false;

    try {
        evaluator.evaluate_accuracy(
            classification_network,
            classification_inputs,
            {
                Tensor({0.0f, 0.0f}, {1, 2}),
                Tensor({0.0f, 1.0f}, {1, 2})
            }
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Invalid one-hot target should be rejected"
    );

    // Test 13: NaN prediction afwijzen.

    threw = false;

    try {
        Sequential nan_network = create_nan_network();

        evaluator.evaluate_mse(
            nan_network,
            {Tensor({1.0f}, {1, 1})},
            {Tensor({1.0f}, {1, 1})}
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "NaN predictions should be rejected"
    );

    // Test 14: Inf prediction afwijzen.

    threw = false;

    try {
        Sequential inf_network = create_inf_network();

        evaluator.evaluate_mse(
            inf_network,
            {Tensor({1.0f}, {1, 1})},
            {Tensor({1.0f}, {1, 1})}
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Infinite predictions should be rejected"
    );

    // Test 15: NaN target afwijzen.

    threw = false;

    try {
        const float nan =
            std::numeric_limits<float>::quiet_NaN();

        evaluator.evaluate_mse(
            network,
            {Tensor({1.0f}, {1, 1})},
            {Tensor({nan}, {1, 1})}
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "NaN targets should be rejected"
    );

    // Test 16: Inf target afwijzen.

    threw = false;

    try {
        const float inf =
            std::numeric_limits<float>::infinity();

        evaluator.evaluate_mse(
            network,
            {Tensor({1.0f}, {1, 1})},
            {Tensor({inf}, {1, 1})}
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Infinite targets should be rejected"
    );

    // Test 17: MSE accumulation overflow afwijzen.

    threw = false;

    try {
        Sequential large_network =
            create_large_output_network(1.5e19f);

        const std::vector<Tensor> large_inputs = {
            Tensor({1.0f}, {1, 1}),
            Tensor({1.0f}, {1, 1})
        };

        const std::vector<Tensor> large_targets = {
            Tensor({0.0f}, {1, 1}),
            Tensor({0.0f}, {1, 1})
        };

        evaluator.evaluate_mse(
            large_network,
            large_inputs,
            large_targets
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "MSE accumulation overflow should be rejected"
    );

    // Test 18: MAE accumulation overflow afwijzen.

    threw = false;

    try {
        Sequential large_network =
            create_large_output_network(2.0e38f);

        const std::vector<Tensor> large_inputs = {
            Tensor({1.0f}, {1, 1}),
            Tensor({1.0f}, {1, 1})
        };

        const std::vector<Tensor> large_targets = {
            Tensor({0.0f}, {1, 1}),
            Tensor({0.0f}, {1, 1})
        };

        evaluator.evaluate_mae(
            large_network,
            large_inputs,
            large_targets
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "MAE accumulation overflow should be rejected"
    );


    // Test 19: Cross-Entropy met twee samples.
    // Logits zijn [1, 0].
    // De targets zijn respectievelijk klasse 0 en klasse 1.

    const float cross_entropy =
        evaluator.evaluate_cross_entropy(
            classification_network,
            classification_inputs,
            classification_targets
        );

    const float expected_cross_entropy =
        (
            std::log1p(std::exp(-1.0f)) +
            std::log1p(std::exp(1.0f))
        ) / 2.0f;

    check(
        std::fabs(
            cross_entropy - expected_cross_entropy
        ) < 1e-6f,
        "Incorrect Cross-Entropy"
    );

    // Test 20: Cross-Entropy met zeer grote logits.
    // De berekening moet numeriek stabiel blijven.

    Sequential large_logits_network;

    large_logits_network.add(
        Linear(
            Tensor({0.0f, 0.0f}, {1, 2}),
            Tensor({1e30f, -1e30f}, {2})
        )
    );

    const float large_logits_loss =
        evaluator.evaluate_cross_entropy(
            large_logits_network,
            {Tensor({0.0f}, {1, 1})},
            {Tensor({0.0f, 1.0f}, {1, 2})}
        );

    check(
        std::isfinite(large_logits_loss) &&
        std::fabs(
            large_logits_loss - 2e30f
        ) < 1e24f,
        "Cross-Entropy should handle large logits"
    );

    // Test 21: NaN logits afwijzen.

    threw = false;

    try {
        Sequential nan_network = create_nan_network();

        evaluator.evaluate_cross_entropy(
            nan_network,
            {Tensor({1.0f}, {1, 1})},
            {Tensor({1.0f}, {1, 1})}
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross-Entropy should reject NaN logits"
    );

    // Test 22: Inf logits afwijzen.

    threw = false;

    try {
        Sequential inf_network = create_inf_network();

        evaluator.evaluate_cross_entropy(
            inf_network,
            {Tensor({1.0f}, {1, 1})},
            {Tensor({1.0f}, {1, 1})}
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross-Entropy should reject infinite logits"
    );

    // Test 23: Ongeldige one-hot targets afwijzen.

    threw = false;

    try {
        evaluator.evaluate_cross_entropy(
            classification_network,
            classification_inputs,
            {
                Tensor({0.0f, 0.0f}, {1, 2}),
                Tensor({0.0f, 1.0f}, {1, 2})
            }
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross-Entropy should reject invalid one-hot targets"
    );

    // Test 24: Verkeerd aantal targetklassen afwijzen.

    threw = false;

    try {
        evaluator.evaluate_cross_entropy(
            classification_network,
            classification_inputs,
            {
                Tensor({1.0f, 0.0f, 0.0f}, {1, 3}),
                Tensor({0.0f, 1.0f, 0.0f}, {1, 3})
            }
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    check(
        threw,
        "Cross-Entropy should reject mismatched class counts"
    );

    std::cout << "All evaluator tests passed!\n";

    return 0;
}
