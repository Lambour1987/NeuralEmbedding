//15-12-2026

#pragma once

#include "Parameter.h"

#include <vector>

class Trainable {
public:
    virtual ~Trainable() = default;

    virtual std::vector<Parameter*> parameters() = 0;
};