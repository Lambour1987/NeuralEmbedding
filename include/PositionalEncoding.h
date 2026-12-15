//14-12-2026

#pragma once

#include "Tensor.h"

#include <cstddef>

class PositionalEncoding
{
public:
    explicit PositionalEncoding(
        std::size_t embedding_dim
    );

    Tensor forward(const Tensor& embeddings) const;

private:
    std::size_t embedding_dim_;
};