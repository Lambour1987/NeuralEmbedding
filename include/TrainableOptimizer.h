//16-12-26

#pragma once

#include "Trainable.h"

class TrainableOptimizer {
public:
    virtual ~TrainableOptimizer() = default;

    virtual void step(Trainable& model) = 0;
};