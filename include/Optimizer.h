// 30-11-2026

#pragma once

#include "Sequential.h"
#include <cstdint>
#include <vector>

class Optimizer {
public:
    virtual ~Optimizer() = default;

    virtual void step(Sequential& network) = 0;

    virtual float learning_rate() const = 0;

    virtual void set_learning_rate(float learning_rate) = 0;
};