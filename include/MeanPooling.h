//17-12-26

#pragma once

#include "Tensor.h"
#include "TextEncoder.h"

#include <optional>
#include <vector>
#include <cstddef>

class MeanPooling : public TextEncoder
{
public:
    Tensor forward(
        const Tensor& token_embeddings,
        const std::vector<int>& token_ids,
        std::optional<int> padding_idx = 0
    ) override;

    Tensor backward(
        const Tensor& sentence_gradient
    ) override;

private:
    std::vector<bool> valid_tokens_;
    std::size_t embedding_dim_ = 0;
    std::size_t valid_token_count_ = 0;
    bool forward_cache_valid_ = false;
};