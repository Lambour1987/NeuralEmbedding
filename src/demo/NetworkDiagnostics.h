//1-12-2026

#pragma once

#include "Sequential.h"

#include <vector>

void inspect_activations(
    Sequential& network,
    const std::vector<Tensor>& inputs
);

void inspect_neuron_activity(
    Sequential& network,
    const std::vector<Tensor>& inputs
);

void inspect_weights(const Sequential& network);

void inspect_initial_gradients(
    Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
);

void inspect_gradients(
    Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
);

void run_initial_diagnostics(
    Sequential& relu_network,
    Sequential& leaky_network,
    Sequential& diagnostic_network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
);