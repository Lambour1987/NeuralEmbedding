//15-12-2026
//16-12-2026 volledig aangepast


#pragma once

#include "Parameter.h"
#include "ParameterUpdate.h"

#include <vector>

class Trainable
{
public:
    virtual ~Trainable() = default;

    virtual std::vector<Parameter*> parameters() = 0;

    virtual void apply_parameter_updates(
        const std::vector<ParameterUpdate>& updates
    ) = 0;
};
