// 30-11-2026
// 8-12-2026


#pragma once

#include "Sequential.h"
#include "OptimizerState.h"

#include <cstdint>

class Optimizer {
public:
    virtual ~Optimizer() = default;

    virtual void step(Sequential& network) = 0;

    virtual float learning_rate() const = 0;

    virtual void set_learning_rate(float learning_rate) = 0;

    virtual OptimizerType type() const = 0;
};
