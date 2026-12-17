//17-12-26


#include "MeanPooling.h"

#include <cmath>
#include <stdexcept>
#include <utility>

void MeanPooling::invalidate_cache()
{
    valid_tokens_.clear();
    embedding_dim_ = 0;
    valid_token_count_ = 0;
    forward_cache_valid_ = false;
}

Tensor MeanPooling::forward(
    const Tensor& token_embeddings,
    const std::vector<int>& token_ids,
    std::optional<int> padding_idx
)
{
    const std::vector<std::size_t>& shape = token_embeddings.shape();

    // Token embeddings must have shape [sequence_length, embedding_dim].
    if (shape.size() != 2)
    {
        throw std::invalid_argument(
            "MeanPooling expects token embeddings with rank 2."
        );
    }

    const std::size_t sequence_length = shape[0];
    const std::size_t embedding_dim = shape[1];

    if (sequence_length == 0 || embedding_dim == 0)
    {
        throw std::invalid_argument(
            "MeanPooling requires non-empty token embeddings."
        );
    }

    if (token_ids.size() != sequence_length)
    {
        throw std::invalid_argument(
            "Token ID count must match the embedding sequence length."
        );
    }

    std::vector<bool> valid_tokens(sequence_length, true);
    std::size_t valid_token_count = 0;

    for (std::size_t token_index = 0;
         token_index < sequence_length;
         ++token_index)
    {
        const bool is_padding =
            padding_idx.has_value() &&
            token_ids[token_index] == padding_idx.value();

        valid_tokens[token_index] = !is_padding;

        if (!is_padding)
        {
            ++valid_token_count;
        }
    }

    if (valid_token_count == 0)
    {
        throw std::invalid_argument(
            "MeanPooling cannot pool a sequence containing only padding tokens."
        );
    }

    std::vector<float> sentence_embedding(embedding_dim, 0.0f);

    const std::vector<float>& embedding_data = token_embeddings.data();

    for (std::size_t token_index = 0;
         token_index < sequence_length;
         ++token_index)
    {
        if (!valid_tokens[token_index])
        {
            continue;
        }

        for (std::size_t dimension = 0;
             dimension < embedding_dim;
             ++dimension)
        {
            const std::size_t index =
                token_index * embedding_dim + dimension;

            const float value = embedding_data[index];

            if (!std::isfinite(value))
            {
                throw std::invalid_argument(
                    "Token embeddings must contain only finite values."
                );
            }

            sentence_embedding[dimension] += value;
        }
    }

    const float divisor = static_cast<float>(valid_token_count);

    for (float& value : sentence_embedding)
    {
        value /= divisor;

        if (!std::isfinite(value))
        {
            throw std::overflow_error(
                "MeanPooling produced a non-finite sentence embedding."
            );
        }
    }

    Tensor result(
        std::move(sentence_embedding),
        {embedding_dim}
    );

    // Commit the cache only after the forward pass succeeds.
    valid_tokens_ = std::move(valid_tokens);
    embedding_dim_ = embedding_dim;
    valid_token_count_ = valid_token_count;
    forward_cache_valid_ = true;

    return result;
}

Tensor MeanPooling::backward(
    const Tensor& sentence_gradient
)
{
    if (!forward_cache_valid_)
    {
        throw std::logic_error(
            "MeanPooling backward requires a successful forward pass."
        );
    }

    if (sentence_gradient.shape() !=
        std::vector<std::size_t>{embedding_dim_})
    {
        throw std::invalid_argument(
            "Sentence gradient shape does not match the embedding dimension."
        );
    }

    const float divisor = static_cast<float>(valid_token_count_);

    std::vector<float> token_gradients(
        valid_tokens_.size() * embedding_dim_,
        0.0f
    );

    const std::vector<float>& gradient_data = sentence_gradient.data();

    for (std::size_t dimension = 0;
         dimension < embedding_dim_;
         ++dimension)
    {
        const float gradient = gradient_data[dimension];

        if (!std::isfinite(gradient))
        {
            throw std::invalid_argument(
                "Sentence gradients must contain only finite values."
            );
        }

        const float distributed_gradient = gradient / divisor;

        if (!std::isfinite(distributed_gradient))
        {
            throw std::overflow_error(
                "MeanPooling produced a non-finite token gradient."
            );
        }

        for (std::size_t token_index = 0;
             token_index < valid_tokens_.size();
             ++token_index)
        {
            if (!valid_tokens_[token_index])
            {
                continue;
            }

            const std::size_t index =
                token_index * embedding_dim_ + dimension;

            token_gradients[index] = distributed_gradient;
        }
    }

    return Tensor(
        std::move(token_gradients),
        {valid_tokens_.size(), embedding_dim_}
    );
}
