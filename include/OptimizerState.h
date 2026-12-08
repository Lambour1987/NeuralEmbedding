//7-12-2026

#pragma once

#include "Sequential.h"

#include <cstdint>
#include <vector>

enum class OptimizerType : std::uint8_t {
    GradientDescent = 0,
    Momentum = 1,
    Adam = 2
};

struct OptimizerNetworkMetadata {
    std::vector<LayerType> layer_types;
    std::vector<float> negative_slopes;
};

struct MomentumState {
    bool initialized = false;

    OptimizerNetworkMetadata network_metadata;

    std::vector<Tensor> weight_velocity;
    std::vector<Tensor> bias_velocity;
};

struct AdamState {
    bool initialized = false;

    OptimizerNetworkMetadata network_metadata;

    std::uint64_t time_step = 0;

    std::vector<Tensor> weight_m;
    std::vector<Tensor> weight_v;

    std::vector<Tensor> bias_m;
    std::vector<Tensor> bias_v;
};