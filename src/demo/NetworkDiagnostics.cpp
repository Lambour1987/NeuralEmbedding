// 1-12-2026

#include "NetworkDiagnostics.h"

#include "Loss.h"

#include <iostream>
#include <iomanip>
#include <vector>
#include <stdexcept>

void inspect_activations(
    Sequential& network,
    const std::vector<Tensor>& inputs
) {
    std::cout << "\n=== Hidden layer activations ===\n";

    std::cout << std::setw(8) << "Input"
              << std::setw(12) << "h1"
              << std::setw(12) << "h2"
              << std::setw(12) << "z1"
              << std::setw(12) << "z2"
              << std::setw(12) << "a1"
              << std::setw(12) << "a2"
              << '\n';

    for (const Tensor& input : inputs) {
        network.forward(input);

        const auto& hidden1 = network.linear_output(0);
        const auto& hidden2 = network.linear_output(1);

        const Tensor activation1 = network.activation_output(0);
        const Tensor activation2 = network.activation_output(1);

        std::cout << std::setw(8) << input.data()[0];

        for (float value : hidden1.data()) {
            std::cout << std::setw(12) << value;
        }

        for (float value : hidden2.data()) {
            std::cout << std::setw(12) << value;
        }

        for (float value : activation1.data()) {
            std::cout << std::setw(12) << value;
        }

        for (float value : activation2.data()) {
            std::cout << std::setw(12) << value;
        }

        std::cout << '\n';
    }
}

void inspect_neuron_activity(
    Sequential& network,
    const std::vector<Tensor>& inputs
) {
    std::cout << "\n=== Neuron activity ===\n";

    for (std::size_t layer = 0; layer < 2; ++layer) {
        network.forward(inputs[0]);

        const std::size_t neuron_count =
            network.activation_output(layer).size();

        std::vector<std::size_t> positive_counts(neuron_count, 0);
        std::vector<std::size_t> negative_counts(neuron_count, 0);
        std::vector<std::size_t> zero_counts(neuron_count, 0);

        for (const Tensor& input : inputs) {
            network.forward(input);

            const Tensor& activations =
                network.activation_output(layer);

            for (std::size_t neuron = 0;
                 neuron < neuron_count;
                 ++neuron) {

                const float value = activations.data()[neuron];

                if (value > 0.0f) {
                    ++positive_counts[neuron];
                }
                else if (value < 0.0f) {
                    ++negative_counts[neuron];
                }
                else {
                    ++zero_counts[neuron];
                }
            }
        }

        std::cout << "\nLayer " << layer << ":\n";

        for (std::size_t neuron = 0;
             neuron < neuron_count;
             ++neuron) {

            std::cout << "Neuron " << neuron
                      << ": "
                      << positive_counts[neuron] << " positive, "
                      << negative_counts[neuron] << " negative, "
                      << zero_counts[neuron] << " zero\n";
        }
    }
}

void inspect_weights(const Sequential& network) {
    std::cout << "\n=== Network parameters ===\n";

    for (std::size_t layer = 0; layer < network.size(); ++layer) {
        const Tensor& weights = network.weights(layer);
        const Tensor& bias = network.bias(layer);

        std::cout << "\nLayer " << layer << '\n';

        std::cout << "Weight shape: ";
        for (std::size_t dimension : weights.shape()) {
            std::cout << dimension << " ";
        }

        std::cout << "\nWeights: ";
        for (float value : weights.data()) {
            std::cout << value << " ";
        }

        std::cout << "\nBias: ";
        for (float value : bias.data()) {
            std::cout << value << " ";
        }

        std::cout << '\n';
    }
}

void inspect_initial_gradients(
    Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
) {
    network.zero_grad();

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        Tensor predictions = network.forward(inputs[i]);

        Tensor loss_gradients =
            mean_squared_error_backward(
                predictions,
                targets[i]
            );

        network.backward(loss_gradients, true);
    }

    network.scale_gradients(
        1.0f / static_cast<float>(inputs.size())
    );

    std::cout << "\n=== Initial averaged gradients ===\n";

    for (std::size_t layer = 0; layer < network.size(); ++layer) {
        std::cout << "\nLayer " << layer << '\n';

        std::cout << "Weights: ";
        for (float value : network.weight_gradients(layer).data()) {
            std::cout << value << " ";
        }

        std::cout << "\nBias: ";
        for (float value : network.bias_gradients(layer).data()) {
            std::cout << value << " ";
        }

        std::cout << '\n';
    }
}

void inspect_gradients(
    Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
) {
    if (inputs.empty() || inputs.size() != targets.size()) {
        throw std::invalid_argument(
            "Gradient inspection requires matching non-empty datasets."
        );
    }

    network.zero_grad();

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        Tensor predictions = network.forward(inputs[i]);

        Tensor loss_gradients =
            mean_squared_error_backward(
                predictions,
                targets[i]
            );

        network.backward(loss_gradients, true);
    }

    network.scale_gradients(
        1.0f / static_cast<float>(inputs.size())
    );

    std::cout << "\n=== Gradient inspection ===\n";

    for (std::size_t layer = 0; layer < network.size(); ++layer) {
        std::cout << "\nLayer " << layer << '\n';

        std::cout << "Weight gradients: ";

        for (float value : network.weight_gradients(layer).data()) {
            std::cout << value << " ";
        }

        std::cout << "\nBias gradients: ";

        for (float value : network.bias_gradients(layer).data()) {
            std::cout << value << " ";
        }

        std::cout << '\n';
    }
}

void run_initial_diagnostics(
    Sequential& relu_network,
    Sequential& leaky_network,
    Sequential& diagnostic_network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
) {
    std::cout << "\n=== Initial ReLU neuron activity ===\n";
    inspect_neuron_activity(relu_network, inputs);

    std::cout << "\n=== Initial Leaky ReLU neuron activity ===\n";
    inspect_neuron_activity(leaky_network, inputs);

    std::cout << "\n=== Initial ReLU weights ===\n";
    inspect_weights(relu_network);

    std::cout << "\n=== Initial Leaky ReLU weights ===\n";
    inspect_weights(leaky_network);

    inspect_initial_gradients(
        diagnostic_network,
        inputs,
        targets
    );
}
