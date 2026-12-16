//16-12-2026
//16-12-2026: En ook volledig vervangen

#pragma once

#include "Tensor.h"

#include <cstdint>
#include <string>
#include <vector>

// Stores the internal state of a TrainableAdam optimizer.
//
// The state contains the timestep and the first and second
// gradient moments for every registered model parameter.
//
// Parameter names and shapes are stored to ensure that a
// restored optimizer state belongs to the correct model.
struct TrainableAdamState {
    // Indicates whether the optimizer has initialized its state.
    bool initialized = false;

    // Number of completed optimization steps.
    std::uint64_t time_step = 0;

    // Identifies the parameters associated with this state.
    std::vector<std::string> parameter_names;
    std::vector<std::vector<std::size_t>> parameter_shapes;

    // Adam first and second moment estimates.
    std::vector<Tensor> first_moments;
    std::vector<Tensor> second_moments;
};
