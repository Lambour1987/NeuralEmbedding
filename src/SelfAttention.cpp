//15-12-2026

#include "SelfAttention.h"
#include "TensorOps.h"
#include "Activations.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <limits>
#include <utility>

SelfAttention::SelfAttention(
    std::size_t embedding_dim,
    std::size_t head_dim,
    unsigned int seed
)
    : embedding_dim_(embedding_dim),
      head_dim_(head_dim)
{
    if (embedding_dim_ == 0 || head_dim_ == 0) {
        throw std::invalid_argument(
            "Embedding and head dimensions must be greater than zero"
        );
    }

    if (head_dim_ > std::numeric_limits<std::size_t>::max() / embedding_dim_) {
        throw std::overflow_error(
            "Attention weight dimensions exceed maximum size"
        );
    }

    const std::size_t weight_count = embedding_dim_ * head_dim_;

    query_weights_.resize(weight_count);
    key_weights_.resize(weight_count);
    value_weights_.resize(weight_count);

    std::mt19937 generator(seed);

    const double dimension_sum =
    static_cast<double>(embedding_dim_) +
    static_cast<double>(head_dim_);

    const float limit = static_cast<float>(
    std::sqrt(6.0 / dimension_sum)
);

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    for (std::size_t i = 0; i < weight_count; ++i) {
        query_weights_[i] = distribution(generator);
        key_weights_[i] = distribution(generator);
        value_weights_[i] = distribution(generator);
    }
}

Tensor SelfAttention::forward(const Tensor& input) const
{
    const auto& shape = input.shape();

    if (shape.size() != 2) {
        throw std::invalid_argument(
            "SelfAttention requires a 2D input tensor"
        );
    }

    if (shape[1] != embedding_dim_) {
        throw std::invalid_argument(
            "Input embedding dimension does not match SelfAttention"
        );
    }

    if (shape[0] == 0) {
        throw std::invalid_argument(
            "SelfAttention requires a non-empty sequence"
        );
    }

    for (const float value : input.data()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "SelfAttention input must contain only finite values"
            );
        }
    }

    const Tensor query_weights(
        query_weights_,
        {embedding_dim_, head_dim_}
    );

    const Tensor key_weights(
        key_weights_,
        {embedding_dim_, head_dim_}
    );

    const Tensor value_weights(
        value_weights_,
        {embedding_dim_, head_dim_}
    );

    const Tensor queries = matmul(input, query_weights);
    const Tensor keys = matmul(input, key_weights);
    const Tensor values = matmul(input, value_weights);
    const Tensor transposed_keys = transpose(keys);

    Tensor scores = matmul(queries, transposed_keys);

    const float scale = std::sqrt(
    static_cast<float>(head_dim_)
    );

    std::vector<float> scaled_scores = scores.data();

    for (float& score : scaled_scores) {
        score /= scale;
    }

    scores = Tensor(std::move(scaled_scores), scores.shape());

    const Tensor attention_weights = softmax(scores);

    const Tensor output = matmul(attention_weights, values);

    return output;
}