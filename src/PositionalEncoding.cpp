//14-12-2026

#include "PositionalEncoding.h"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

PositionalEncoding::PositionalEncoding(
    std::size_t embedding_dim
)
    : embedding_dim_(embedding_dim)
{
    if (embedding_dim_ == 0) {
        throw std::invalid_argument(
            "Embedding dimension must be greater than zero"
        );
    }
}

Tensor PositionalEncoding::forward(
    const Tensor& embeddings
) const
{
    const auto& shape = embeddings.shape();

    std::size_t batch_size = 1;
    std::size_t sequence_length = 0;

    if (shape.size() == 2) {
        sequence_length = shape[0];
    }
    else if (shape.size() == 3) {
        batch_size = shape[0];
        sequence_length = shape[1];
    }
    else {
        throw std::invalid_argument(
            "PositionalEncoding requires a 2D or 3D tensor"
        );
    }

    if (shape.back() != embedding_dim_) {
        throw std::invalid_argument(
            "Embedding dimension does not match PositionalEncoding"
        );
    }

    if (batch_size == 0 || sequence_length == 0) {
        throw std::invalid_argument(
            "Batch size and sequence length must be greater than zero"
        );
    }

    std::vector<float> result = embeddings.data();

    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        for (std::size_t pos = 0; pos < sequence_length; ++pos) {

            const std::size_t token_offset =
                (batch * sequence_length + pos) * embedding_dim_;

            for (std::size_t dim = 0;
                 dim < embedding_dim_;
                 ++dim) {

                const std::size_t pair_index = dim / 2;

                const double exponent =
                    (2.0 * static_cast<double>(pair_index)) /
                    static_cast<double>(embedding_dim_);

                const double denominator =
                    std::pow(10000.0, exponent);

                const double angle =
                    static_cast<double>(pos) / denominator;

                double position_value;

                if (dim % 2 == 0) {
                    position_value = std::sin(angle);
                }
                else {
                    position_value = std::cos(angle);
                }

                result[token_offset + dim] +=
                    static_cast<float>(position_value);
            }
        }
    }

    return Tensor(
        std::move(result),
        shape
    );
}