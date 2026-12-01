//1-12-2026

#pragma once

#include "Tensor.h"

#include <vector>

struct DemoDataset {
    std::vector<Tensor> inputs;
    std::vector<Tensor> targets;
};

DemoDataset create_demo_dataset();