//30-12-2026


#pragma once

#include "TextEncoder.h"
#include "Trainable.h"

class TrainableTextEncoder : public TextEncoder, public Trainable
{
public:
    virtual ~TrainableTextEncoder() = default;

    virtual void zero_grad() = 0;
};
