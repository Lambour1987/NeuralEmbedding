//30-12-2026

#pragma once

#include "Tensor.h"

#include <optional>
#include <vector>

class TextEncoder
{
public:
    virtual ~TextEncoder() = default;

    virtual Tensor forward(
        const Tensor& token_embeddings,
        const std::vector<int>& token_ids,
        std::optional<int> padding_idx = 0
    ) = 0;

    virtual Tensor backward(
        const Tensor& sentence_gradient
    ) = 0;
};