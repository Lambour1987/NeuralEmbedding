//16-12-2026

#pragma once

#include "Tensor.h"

#include <string>

struct ParameterUpdate
{
    std::string name;
    Tensor value;
};