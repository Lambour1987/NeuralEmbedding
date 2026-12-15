//15-12-2026

//15-12-2026

#pragma once

#include "Tensor.h"

#include <stdexcept>
#include <string>

struct Parameter {
    std::string name;
    Tensor* value = nullptr;
    const Tensor* gradient = nullptr;

    void validate() const
    {
        if (name.empty()) {
            throw std::invalid_argument(
                "Parameter name cannot be empty"
            );
        }

        if (value == nullptr || gradient == nullptr) {
            throw std::invalid_argument(
                "Parameter value and gradient must be valid"
            );
        }

        if (value->shape() != gradient->shape()) {
            throw std::invalid_argument(
                "Parameter and gradient shapes must match"
            );
        }
    }
};