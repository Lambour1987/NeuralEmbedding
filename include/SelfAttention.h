//15-12-2026

#pragma once

#include "Tensor.h"

#include <cstddef>
#include <vector>

class SelfAttention
{
public:
    SelfAttention(
        std::size_t embedding_dim,
        std::size_t head_dim,
        unsigned int seed = 42
    );

    Tensor forward(const Tensor& input) const;

private:
    std::size_t embedding_dim_;
    std::size_t head_dim_;

    std::vector<float> query_weights_;
    std::vector<float> key_weights_;
    std::vector<float> value_weights_;
};