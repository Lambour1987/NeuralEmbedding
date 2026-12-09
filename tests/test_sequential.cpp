
// 28-10-2026
// 24-11-2026

#include "Sequential.h"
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

void test_sequential_sigmoid_tanh_forward() {
    Sequential network;

    // Eerste laag: Sigmoid (2 -> 2)
    network.add(
        LinearSigmoid(
            Tensor(
                {1.0f, 0.0f,
                 0.0f, 1.0f},
                {2, 2}
            ),
            Tensor({0.0f, 0.0f}, {2})
        )
    );

    // Tweede laag: Tanh (2 -> 1)
    network.add(
        LinearTanh(
            Tensor({1.0f, 1.0f}, {2, 1}),
            Tensor({0.0f}, {1})
        )
    );

    Tensor input(
        {0.0f, 0.0f},
        {1, 2}
    );

    Tensor output = network.forward(input);

    const float sigmoid_zero = 0.5f;
    const float expected = std::tanh(2.0f * sigmoid_zero);

    check(
        network.size() == 2,
        "Sigmoid/Tanh network should contain two layers"
    );

    check(
        output.shape() == std::vector<std::size_t>{1, 1},
        "Sigmoid/Tanh output shape is incorrect"
    );

    check(
        std::fabs(output.data()[0] - expected) < 1e-6f,
        "Sigmoid/Tanh forward output is incorrect"
    );
}


void test_sequential_mixed_activation_backward() {
    Sequential network;

    // Layer 0: ReLU (2 -> 2)
    network.add(
        LinearReLU(
            Tensor(
                {1.0f, 0.0f,
                 0.0f, 1.0f},
                {2, 2}
            ),
            Tensor({0.0f, 0.0f}, {2})
        )
    );

    // Layer 1: LeakyReLU (2 -> 2)
    network.add(
        LinearLeakyReLU(
            Tensor(
                {1.0f, 0.0f,
                 0.0f, 1.0f},
                {2, 2}
            ),
            Tensor({0.0f, 0.0f}, {2}),
            0.1f
        )
    );

    // Layer 2: Sigmoid (2 -> 2)
    network.add(
        LinearSigmoid(
            Tensor(
                {1.0f, 0.0f,
                 0.0f, 1.0f},
                {2, 2}
            ),
            Tensor({0.0f, 0.0f}, {2})
        )
    );

    // Layer 3: Tanh (2 -> 1)
    network.add(
        LinearTanh(
            Tensor({1.0f, 1.0f}, {2, 1}),
            Tensor({0.0f}, {1})
        )
    );

    Tensor input(
        {0.5f, 1.0f},
        {1, 2}
    );

    Tensor output = network.forward(input);

    check(
        output.shape() == std::vector<std::size_t>{1, 1},
        "Mixed activation output shape is incorrect"
    );

    Tensor output_gradients(
        {1.0f},
        {1, 1}
    );

    Tensor input_gradients =
        network.backward(output_gradients);

    check(
        input_gradients.shape() == std::vector<std::size_t>{1, 2},
        "Mixed activation input gradient shape is incorrect"
    );

    for (float gradient : input_gradients.data()) {
        check(
            std::isfinite(gradient),
            "Mixed activation produced a non-finite input gradient"
        );
    }

    for (std::size_t i = 0; i < network.size(); ++i) {
        const Tensor& weight_gradients =
            network.weight_gradients(i);

        const Tensor& bias_gradients =
            network.bias_gradients(i);

        for (float gradient : weight_gradients.data()) {
            check(
                std::isfinite(gradient),
                "Mixed activation produced a non-finite weight gradient"
            );
        }

        for (float gradient : bias_gradients.data()) {
            check(
                std::isfinite(gradient),
                "Mixed activation produced a non-finite bias gradient"
            );
        }
    }
}


void test_sequential_mixed_activation_numerical_gradients() {
    const Tensor input({0.5f, 1.0f}, {1, 2});
    const Tensor targets({0.3f}, {1, 1});

    // Alle trainbare parameters van het netwerk in één vector.
    //
    // Layer 0: ReLU       weights [0..3],   bias [4..5]
    // Layer 1: LeakyReLU  weights [6..9],   bias [10..11]
    // Layer 2: Sigmoid    weights [12..15], bias [16..17]
    // Layer 3: Tanh       weights [18..19], bias [20]

    const std::vector<float> parameters = {
        // ReLU: 2 -> 2
        1.0f, 0.0f,
        0.0f, 1.0f,
        0.1f, 0.2f,

        // LeakyReLU: 2 -> 2
        1.0f, 0.0f,
        0.0f, -1.0f,
        0.0f, 0.0f,

        // Sigmoid: 2 -> 2
        1.0f, 0.0f,
        0.0f, 1.0f,
        0.1f, -0.1f,

        // Tanh: 2 -> 1
        0.7f, -0.4f,
        0.05f
    };

    auto build_network = [](const std::vector<float>& p) {
        Sequential network;

        network.add(
            LinearReLU(
                Tensor(
                    {p[0], p[1], p[2], p[3]},
                    {2, 2}
                ),
                Tensor({p[4], p[5]}, {2})
            )
        );

        network.add(
            LinearLeakyReLU(
                Tensor(
                    {p[6], p[7], p[8], p[9]},
                    {2, 2}
                ),
                Tensor({p[10], p[11]}, {2}),
                0.1f
            )
        );

        network.add(
            LinearSigmoid(
                Tensor(
                    {p[12], p[13], p[14], p[15]},
                    {2, 2}
                ),
                Tensor({p[16], p[17]}, {2})
            )
        );

        network.add(
            LinearTanh(
                Tensor({p[18], p[19]}, {2, 1}),
                Tensor({p[20]}, {1})
            )
        );

        return network;
    };

    // Bereken de loss voor een bepaalde parameterconfiguratie.
    auto calculate_loss = [&](const std::vector<float>& p) {
        Sequential network = build_network(p);
        const Tensor predictions = network.forward(input);

        return mean_squared_error(predictions, targets);
    };

    // Analytische gradients via backpropagation.
    Sequential network = build_network(parameters);

    const Tensor predictions = network.forward(input);
    const Tensor loss_gradients =
        mean_squared_error_backward(predictions, targets);

    network.backward(loss_gradients);

    // Verzamel alle analytische parametergradients.
    std::vector<float> analytical_gradients;

    for (std::size_t layer = 0; layer < network.size(); ++layer) {
        const Tensor& weight_gradients =
            network.weight_gradients(layer);

        const Tensor& bias_gradients =
            network.bias_gradients(layer);

        analytical_gradients.insert(
            analytical_gradients.end(),
            weight_gradients.data().begin(),
            weight_gradients.data().end()
        );

        analytical_gradients.insert(
            analytical_gradients.end(),
            bias_gradients.data().begin(),
            bias_gradients.data().end()
        );
    }

    check(
        analytical_gradients.size() == parameters.size(),
        "Mixed activation gradient count is incorrect"
    );

    // Vergelijk met central finite differences.
    const float epsilon = 1e-3f;
    const float tolerance = 2e-3f;

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        std::vector<float> plus = parameters;
        std::vector<float> minus = parameters;

        plus[i] += epsilon;
        minus[i] -= epsilon;

        const float loss_plus = calculate_loss(plus);
        const float loss_minus = calculate_loss(minus);

        const float numerical_gradient =
            (loss_plus - loss_minus) / (2.0f * epsilon);

        const float analytical_gradient =
            analytical_gradients[i];

        const float difference = std::fabs(
            numerical_gradient - analytical_gradient
        );

        if (difference > tolerance) {
            std::cerr
                << "Mixed activation gradient mismatch at parameter "
                << i
                << " | Analytical: " << analytical_gradient
                << " | Numerical: " << numerical_gradient
                << " | Difference: " << difference
                << '\n';
        }

        check(
            difference <= tolerance,
            "Mixed activation numerical gradient check failed"
        );
    }

    std::cout
        << "Sequential mixed activation numerical gradient tests passed!\n";
}


void test_sequential_numerical_gradients() {
    const Tensor input(
        { 0.4f, -0.2f,
         -0.3f,  0.5f},
        {2, 2}
    );

    const Tensor targets(
        {0.2f, 0.4f},
        {2, 1}
    );

    // Beginparameters van het volledige netwerk.
    const std::vector<float> w0 = {
        0.2f, 0.1f,
       -0.1f, 0.3f
    };
    const std::vector<float> b0 = {1.0f, 1.0f};

    const std::vector<float> w1 = {
        0.3f, 0.2f,
        0.1f, 0.25f
    };
    const std::vector<float> b1 = {1.0f, 1.0f};

    const std::vector<float> w2 = {0.4f, -0.2f};
    const std::vector<float> b2 = {0.1f};

    // Bouw steeds een volledig nieuw netwerk met de opgegeven parameters.
    auto build_network = [](
        const std::vector<float>& weights0,
        const std::vector<float>& bias0,
        const std::vector<float>& weights1,
        const std::vector<float>& bias1,
        const std::vector<float>& weights2,
        const std::vector<float>& bias2
    ) {
        Sequential network;

        network.add(
            LinearReLU(
                Tensor(weights0, {2, 2}),
                Tensor(bias0, {2})
            )
        );

        network.add(
            LinearReLU(
                Tensor(weights1, {2, 2}),
                Tensor(bias1, {2})
            )
        );

        network.add(
            Linear(
                Tensor(weights2, {2, 1}),
                Tensor(bias2, {1})
            )
        );

        return network;
    };

    // Bereken de loss voor een bepaalde parameterconfiguratie.
    auto calculate_loss = [&](
        const std::vector<float>& weights0,
        const std::vector<float>& bias0,
        const std::vector<float>& weights1,
        const std::vector<float>& bias1,
        const std::vector<float>& weights2,
        const std::vector<float>& bias2
    ) {
        Sequential network = build_network(
            weights0, bias0,
            weights1, bias1,
            weights2, bias2
        );

        Tensor predictions = network.forward(input);

        return mean_squared_error(predictions, targets);
    };

    // Analytische gradiënten via de echte backpropagation.
    Sequential network = build_network(
        w0, b0, w1, b1, w2, b2
    );

    Tensor predictions = network.forward(input);

    Tensor loss_gradients =
        mean_squared_error_backward(predictions, targets);

    network.backward(loss_gradients);

    const float epsilon = 1e-3f;
    const float tolerance = 2e-3f;

    // Vergelijk analytische en numerieke gradiënten.
    auto compare_gradients = [&](
        const std::vector<float>& parameters,
        const Tensor& analytical_gradients,
        auto calculate_loss_with_parameters,
        const char* label
    ) {
        check(
            parameters.size() == analytical_gradients.data().size(),
            "Gradient check parameter sizes do not match"
        );

        for (std::size_t i = 0; i < parameters.size(); ++i) {
            std::vector<float> plus = parameters;
            std::vector<float> minus = parameters;

            plus[i] += epsilon;
            minus[i] -= epsilon;

            const float loss_plus =
                calculate_loss_with_parameters(plus);

            const float loss_minus =
                calculate_loss_with_parameters(minus);

            const float numerical_gradient =
                (loss_plus - loss_minus) / (2.0f * epsilon);

            const float analytical_gradient =
                analytical_gradients.data()[i];

            const float difference = std::fabs(
                numerical_gradient - analytical_gradient
            );

            if (difference > tolerance) {
                std::cerr
                    << "Gradient mismatch in " << label
                    << " at index " << i
                    << " | Analytical: " << analytical_gradient
                    << " | Numerical: " << numerical_gradient
                    << " | Difference: " << difference
                    << '\n';
            }

            check(
                difference <= tolerance,
                "Sequential numerical gradient check failed"
            );
        }
    };

    // Layer 0: weights en bias.
    compare_gradients(
        w0,
        network.weight_gradients(0),
        [&](const std::vector<float>& candidate) {
            return calculate_loss(
                candidate, b0, w1, b1, w2, b2
            );
        },
        "Layer 0 weights"
    );

    compare_gradients(
        b0,
        network.bias_gradients(0),
        [&](const std::vector<float>& candidate) {
            return calculate_loss(
                w0, candidate, w1, b1, w2, b2
            );
        },
        "Layer 0 bias"
    );

    // Layer 1: weights en bias.
    compare_gradients(
        w1,
        network.weight_gradients(1),
        [&](const std::vector<float>& candidate) {
            return calculate_loss(
                w0, b0, candidate, b1, w2, b2
            );
        },
        "Layer 1 weights"
    );

    compare_gradients(
        b1,
        network.bias_gradients(1),
        [&](const std::vector<float>& candidate) {
            return calculate_loss(
                w0, b0, w1, candidate, w2, b2
            );
        },
        "Layer 1 bias"
    );

    // Layer 2: weights en bias.
    compare_gradients(
        w2,
        network.weight_gradients(2),
        [&](const std::vector<float>& candidate) {
            return calculate_loss(
                w0, b0, w1, b1, candidate, b2
            );
        },
        "Layer 2 weights"
    );

    compare_gradients(
        b2,
        network.bias_gradients(2),
        [&](const std::vector<float>& candidate) {
            return calculate_loss(
                w0, b0, w1, b1, w2, candidate
            );
        },
        "Layer 2 bias"
    );

    std::cout
        << "Sequential numerical gradient tests passed!\n";
}


void test_sequential_sigmoid_tanh_integration() {
    // Bouw een netwerk met Sigmoid, Tanh en een Linear outputlaag.
    auto build_network = []() {
        Sequential network;

        network.add(
            LinearSigmoid(
                Tensor(
                    {0.4f, -0.2f,
                     0.1f,  0.3f},
                    {2, 2}
                ),
                Tensor({0.1f, -0.1f}, {2})
            )
        );

        network.add(
            LinearTanh(
                Tensor(
                    {0.3f, -0.25f,
                     0.2f,  0.4f},
                    {2, 2}
                ),
                Tensor({0.05f, 0.1f}, {2})
            )
        );

        network.add(
            Linear(
                Tensor({0.6f, -0.5f}, {2, 1}),
                Tensor({0.2f}, {1})
            )
        );

        return network;
    };

    const std::vector<float> input_values = {
        0.7f, -0.4f
    };

    const Tensor input(input_values, {1, 2});
    const Tensor targets({0.5f}, {1, 1});

    Sequential network = build_network();

    // 1. Forward-propagatie controleren.
    const Tensor predictions = network.forward(input);

    check(
        predictions.shape() == std::vector<std::size_t>{1, 1},
        "Sigmoid/Tanh network output shape is incorrect"
    );

    check(
        std::isfinite(predictions.data()[0]),
        "Sigmoid/Tanh network produced a non-finite output"
    );

    check(
        network.size() == 3,
        "Sigmoid/Tanh network should contain three layers"
    );

    // 2. Loss en backward-propagatie.
    const Tensor loss_gradients =
        mean_squared_error_backward(predictions, targets);

    const Tensor analytical_input_gradients =
        network.backward(loss_gradients);

    check(
        analytical_input_gradients.shape() ==
            std::vector<std::size_t>{1, 2},
        "Sigmoid/Tanh input gradients have incorrect shape"
    );

    for (float gradient : analytical_input_gradients.data()) {
        check(
            std::isfinite(gradient),
            "Sigmoid/Tanh produced a non-finite input gradient"
        );
    }

    // 3. Numerieke gradiënten berekenen via finite differences.
    auto calculate_loss = [&](const std::vector<float>& values) {
        Sequential test_network = build_network();

        const Tensor test_input(values, {1, 2});
        const Tensor test_predictions =
            test_network.forward(test_input);

        return mean_squared_error(test_predictions, targets);
    };

    const float epsilon = 1e-3f;
    const float tolerance = 2e-3f;

    for (std::size_t i = 0; i < input_values.size(); ++i) {
        std::vector<float> plus = input_values;
        std::vector<float> minus = input_values;

        plus[i] += epsilon;
        minus[i] -= epsilon;

        const float loss_plus = calculate_loss(plus);
        const float loss_minus = calculate_loss(minus);

        const float numerical_gradient =
            (loss_plus - loss_minus) / (2.0f * epsilon);

        const float analytical_gradient =
            analytical_input_gradients.data()[i];

        const float difference = std::fabs(
            numerical_gradient - analytical_gradient
        );

        check(
            difference <= tolerance,
            "Sigmoid/Tanh numerical input gradient check failed"
        );
    }

    std::cout
        << "Sequential Sigmoid/Tanh integration tests passed!\n";
}


void test_sequential_update_is_transactional() {
    Sequential network;

    // Eerste laag: 1 -> 1
    network.add(
        Linear(
            Tensor({1.0f}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    // Tweede laag: 1 -> 1
    // Het kleine gewicht zorgt voor een beheersbare gradient
    // die terugloopt naar de eerste laag.
    network.add(
        Linear(
            Tensor({1e-20f}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    const Tensor input({1.0f}, {1, 1});

    network.forward(input);

    // Grote, maar eindige output-gradient.
    const Tensor output_gradients({1e20f}, {1, 1});

    network.backward(output_gradients);

    // Bewaar de oorspronkelijke parameters.
    const Tensor original_weights_0 = network.weights(0);
    const Tensor original_bias_0 = network.bias(0);
    const Tensor original_weights_1 = network.weights(1);
    const Tensor original_bias_1 = network.bias(1);

    bool exception_thrown = false;

    try {
        network.update_parameters(1e20f);
    }
    catch (const std::exception&) {
        exception_thrown = true;
    }

    check(
        exception_thrown,
        "Sequential update should reject an overflowing parameter update"
    );

    // Geen enkele laag mag gedeeltelijk bijgewerkt zijn.
    check(
        network.weights(0).data() == original_weights_0.data(),
        "First layer weights changed after a failed update"
    );

    check(
        network.bias(0).data() == original_bias_0.data(),
        "First layer bias changed after a failed update"
    );

    check(
        network.weights(1).data() == original_weights_1.data(),
        "Second layer weights changed after a failed update"
    );

    check(
        network.bias(1).data() == original_bias_1.data(),
        "Second layer bias changed after a failed update"
    );
}


int main() {
    // Test 1: bestaande Sequential forward-test
    try {
    Tensor input(
        {1.0f, 2.0f,
         3.0f, 4.0f},
        {2, 2}
    );

    Tensor weights1(
        {1.0f,  0.0f,  1.0f,
         0.0f,  1.0f, -1.0f},
        {2, 3}
    );

    Tensor bias1({0.0f, 0.0f, 0.0f}, {3});

    Tensor weights2(
        { 1.0f,  1.0f,
          1.0f, -1.0f,
         -1.0f,  1.0f},
        {3, 2}
    );

    Tensor bias2({0.0f, 0.0f}, {2});

    Sequential network;

    network.add(LinearReLU(weights1, bias1));
    network.add(LinearReLU(weights2, bias2));

    Tensor output = network.forward(input);

    const std::vector<float> expected = {
        3.0f, 0.0f,
        7.0f, 0.0f
    };

    check(network.size() == 2, "Network should contain two layers");

    check(
        output.shape() == std::vector<std::size_t>{2, 2},
        "Output shape is incorrect"
    );

    for (std::size_t i = 0; i < expected.size(); ++i) {
        check(
            std::fabs(output.data()[i] - expected[i]) < 1e-6f,
            "Sequential network produced an incorrect value"
        );
    }

    // Test 2: Sequential met LinearReLU en Linear

    Tensor backward_input(
        {1.0f, 2.0f},
        {1, 2}
    );

    Tensor hidden_weights(
        {1.0f, 0.0f,
         0.0f, 1.0f},
        {2, 2}
    );

    Tensor hidden_bias(
        {0.0f, -3.0f},
        {2}
    );

    Tensor output_weights(
        {2.0f, 3.0f},
        {2, 1}
    );

    Tensor output_bias(
        {0.0f},
        {1}
    );

    Sequential backward_network;

    backward_network.add(
        LinearReLU(hidden_weights, hidden_bias)
    );

    backward_network.add(
        Linear(output_weights, output_bias)
    );

    Tensor backward_output =
        backward_network.forward(backward_input);

    check(
        backward_network.size() == 2,
        "Backward network should contain two layers"
    );

    check(
        backward_output.shape() ==
            std::vector<std::size_t>{1, 1},
        "Backward network output shape is incorrect"
    );

    check(
        std::fabs(backward_output.data()[0] - 2.0f) < 1e-6f,
        "Backward network forward output is incorrect"
    );

    Tensor output_gradients(
        {1.0f},
        {1, 1}
    );

    Tensor input_gradients =
        backward_network.backward(output_gradients);

    check(
        input_gradients.shape() ==
            std::vector<std::size_t>{1, 2},
        "Input gradients have incorrect shape"
    );

    check(
        std::fabs(input_gradients.data()[0] - 2.0f) < 1e-6f,
        "First input gradient is incorrect"
    );

    check(
        std::fabs(input_gradients.data()[1] - 0.0f) < 1e-6f,
        "Second input gradient is incorrect"
    );

    // Test 3: volledige MSE -> Sequential backward integratie

    Tensor integration_input(
        {1.0f, 2.0f},
        {1, 2}
    );

    Sequential integration_network;

    integration_network.add(
        LinearReLU(
            Tensor(
                {1.0f, 0.0f,
                 0.0f, 1.0f},
                {2, 2}
            ),
            Tensor({0.0f, -3.0f}, {2})
        )
    );

    integration_network.add(
        Linear(
            Tensor({2.0f, 3.0f}, {2, 1}),
            Tensor({0.0f}, {1})
        )
    );

    // Forward pass
    Tensor predictions =
        integration_network.forward(integration_input);

    check(
        std::fabs(predictions.data()[0] - 2.0f) < 1e-6f,
        "Integration prediction is incorrect"
    );

    // Loss berekenen
    Tensor targets({0.0f}, {1,1});

    float loss = mean_squared_error(predictions, targets);

    check(
        std::fabs(loss - 4.0f) < 1e-6f,
        "Integration MSE loss is incorrect"
    );

    // Gradient van de loss berekenen
    Tensor loss_gradients =
        mean_squared_error_backward(predictions, targets);

    check(
        std::fabs(loss_gradients.data()[0] - 4.0f) < 1e-6f,
        "Integration loss gradient is incorrect"
    );

    // Backpropagation door het volledige netwerk
    Tensor integration_input_gradients =
        integration_network.backward(loss_gradients);

    check(
        std::fabs(integration_input_gradients.data()[0] - 8.0f) < 1e-6f,
        "Integration first input gradient is incorrect"
    );

    check(
        std::fabs(integration_input_gradients.data()[1] - 0.0f) < 1e-6f,
        "Integration second input gradient is incorrect"
    );

    // Gradients van verborgen laag controleren
    const Tensor& hidden_weight_gradients =
        integration_network.weight_gradients(0);

    const Tensor& hidden_bias_gradients =
        integration_network.bias_gradients(0);

    check(
        hidden_weight_gradients.shape() ==
            std::vector<std::size_t>{2, 2},
        "Hidden weight gradients have incorrect shape"
    );

    check(
    std::fabs(hidden_weight_gradients.data()[0] - 8.0f) < 1e-6f &&
    std::fabs(hidden_weight_gradients.data()[1] - 0.0f) < 1e-6f &&
    std::fabs(hidden_weight_gradients.data()[2] - 16.0f) < 1e-6f &&
    std::fabs(hidden_weight_gradients.data()[3] - 0.0f) < 1e-6f,
    "Hidden weight gradients are incorrect"
    );

    check(
        std::fabs(hidden_bias_gradients.data()[0] - 8.0f) < 1e-6f &&
        std::fabs(hidden_bias_gradients.data()[1] - 0.0f) < 1e-6f,
        "Hidden bias gradients are incorrect"
    );

    // Gradients van de outputlaag controleren
    const Tensor& output_weight_gradients =
        integration_network.weight_gradients(1);

    const Tensor& output_bias_gradients =
        integration_network.bias_gradients(1);

    check(
        output_weight_gradients.shape() ==
            std::vector<std::size_t>{2, 1},
        "Output weight gradients have incorrect shape"
    );

    check(
        std::fabs(output_weight_gradients.data()[0] - 4.0f) < 1e-6f &&
        std::fabs(output_weight_gradients.data()[1] - 0.0f) < 1e-6f,
        "Output weight gradients are incorrect"
    );

    check(
        std::fabs(output_bias_gradients.data()[0] - 4.0f) < 1e-6f,
        "Output bias gradient is incorrect"
    );

    // ==========================================
    // Test 4: Sequential Gradient Descent update
    // ==========================================

    integration_network.update_parameters(0.1f);

    // Forward pass na de parameterupdate
    Tensor updated_predictions =
        integration_network.forward(integration_input);

    check(
        std::fabs(updated_predictions.data()[0] - (-0.4f)) < 1e-5f,
        "Sequential Gradient Descent update produced an incorrect prediction"
    );


    // ==========================================
    // Test 5: Sequential met LinearLeakyReLU
    // ==========================================

    Tensor leaky_input(
        {1.0f, 2.0f},
        {1, 2}
    );

    Sequential leaky_network;

    leaky_network.add(
        LinearLeakyReLU(
            Tensor(
                {1.0f, 0.0f,
                 0.0f, 1.0f},
                {2, 2}
            ),
            Tensor({0.0f, -3.0f}, {2})
        )
    );

    leaky_network.add(
        Linear(
            Tensor({2.0f, 3.0f}, {2, 1}),
            Tensor({0.0f}, {1})
        )
    );

    // Forward: hidden output wordt [1.0, -0.01].
    Tensor leaky_predictions =
        leaky_network.forward(leaky_input);

    check(
        leaky_network.size() == 2,
        "Leaky network should contain two layers"
    );

    check(
        std::fabs(leaky_predictions.data()[0] - 1.97f) < 1e-6f,
        "Leaky network forward output is incorrect"
    );

    // Backpropagation
    Tensor leaky_output_gradients(
        {1.0f},
        {1, 1}
    );

    Tensor leaky_input_gradients =
        leaky_network.backward(leaky_output_gradients);

    check(
        std::fabs(leaky_input_gradients.data()[0] - 2.0f) < 1e-6f,
        "Leaky input gradient 0 is incorrect"
    );

    check(
        std::fabs(leaky_input_gradients.data()[1] - 0.03f) < 1e-6f,
        "Leaky input gradient 1 is incorrect"
    );

    // Hidden layer gradients controleren.
    const Tensor& leaky_weight_gradients =
        leaky_network.weight_gradients(0);

    const Tensor& leaky_bias_gradients =
        leaky_network.bias_gradients(0);

    check(
        std::fabs(leaky_weight_gradients.data()[0] - 2.0f) < 1e-6f &&
        std::fabs(leaky_weight_gradients.data()[1] - 0.03f) < 1e-6f &&
        std::fabs(leaky_weight_gradients.data()[2] - 4.0f) < 1e-6f &&
        std::fabs(leaky_weight_gradients.data()[3] - 0.06f) < 1e-6f,
        "Leaky hidden weight gradients are incorrect"
    );

    check(
        std::fabs(leaky_bias_gradients.data()[0] - 2.0f) < 1e-6f &&
        std::fabs(leaky_bias_gradients.data()[1] - 0.03f) < 1e-6f,
        "Leaky hidden bias gradients are incorrect"
    );


    // ==========================================
    // Test 6: Forward-cache validatie
    // ==========================================

    auto check_logic_error = [](auto&& operation, const char* message) {
        bool exception_thrown = false;

        try {
            operation();
        }
        catch (const std::logic_error&) {
            exception_thrown = true;
        }

        check(exception_thrown, message);
    };

    Tensor cache_input(
        {1.0f, 2.0f},
        {1, 2}
    );

    Tensor cache_weights(
        {1.0f, 2.0f},
        {2, 1}
    );

    Tensor cache_bias(
        {0.0f},
        {1}
    );

    Tensor cache_gradients(
        {1.0f},
        {1, 1}
    );

    // Test 6a: backward zonder forward moet falen.
    Sequential no_forward_network;

    no_forward_network.add(
        Linear(cache_weights, cache_bias)
    );

    check_logic_error(
        [&]() {
            no_forward_network.backward(cache_gradients);
        },
        "Backward without forward should throw logic_error"
    );

    // Test 6b: backward na een mislukte forward moet falen.
    Sequential failed_forward_network;

    failed_forward_network.add(
        Linear(cache_weights, cache_bias)
    );

    // Eerst een succesvolle forward.
    failed_forward_network.forward(cache_input);

    // Daarna een forward met een onjuiste inputvorm.
    Tensor invalid_input(
        {1.0f, 2.0f, 3.0f},
        {1, 3}
    );

    bool forward_exception_thrown = false;

    try {
        failed_forward_network.forward(invalid_input);
    }
    catch (const std::exception&) {
        forward_exception_thrown = true;
    }

    check(
        forward_exception_thrown,
        "Invalid forward input should throw an exception"
    );

    check_logic_error(
        [&]() {
            failed_forward_network.backward(cache_gradients);
        },
        "Backward after failed forward should throw logic_error"
    );

    // Test 6c: set_parameters moet de cache ongeldig maken.
    Sequential parameter_network;

    parameter_network.add(
        Linear(cache_weights, cache_bias)
    );

    parameter_network.forward(cache_input);

    std::vector<LayerParameters> replacement_parameters = {
        {
            LayerType::Linear,
            cache_weights,
            cache_bias,
            0.0f
        }
    };

    parameter_network.set_parameters(replacement_parameters);

    check_logic_error(
        [&]() {
            parameter_network.backward(cache_gradients);
        },
        "Backward after set_parameters should throw logic_error"
    );

    // Een nieuwe forward moet de cache weer geldig maken.
    parameter_network.forward(cache_input);

    Tensor parameter_input_gradients =
        parameter_network.backward(cache_gradients);

    check(
        parameter_input_gradients.shape() ==
            std::vector<std::size_t>{1, 2},
        "Backward after a new forward should succeed"
    );

    // Test 6d: een laag toevoegen moet de cache ongeldig maken.
    Sequential add_layer_network;

    add_layer_network.add(
        Linear(cache_weights, cache_bias)
    );

    add_layer_network.forward(cache_input);

    add_layer_network.add(
        Linear(
            Tensor({1.0f}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    check_logic_error(
        [&]() {
            add_layer_network.backward(cache_gradients);
        },
        "Backward after adding a layer should throw logic_error"
    );

    test_sequential_sigmoid_tanh_forward();

    test_sequential_update_is_transactional();
    std::cout << "Sequential transactional update test passed!\n";

    test_sequential_mixed_activation_backward();

    std::cout << "Sequential mixed activation backward test passed!\n";

    test_sequential_mixed_activation_numerical_gradients();

    std::cout << "Sequential Sigmoid/Tanh forward test passed!\n";
    test_sequential_numerical_gradients();
    test_sequential_sigmoid_tanh_integration();

    std::cout << "Sequential forward-cache tests passed!\n";


    std::cout << "Sequential LinearLeakyReLU test passed!\n";



    std::cout << "Sequential Gradient Descent update test passed!\n";

    std::cout << "Sequential forward test passed!\n";
    std::cout << "Sequential backward test passed!\n";
    std::cout << "MSE and Sequential integration test passed!\n";

            return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "TEST FAILED: " << error.what() << '\n';
        return 1;
    }
}