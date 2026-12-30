//12-12-2026    


#include "Embedding.h"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
    std::size_t checked_matrix_size(
        std::size_t rows,
        std::size_t columns
    )
    {
        if (rows == 0 || columns == 0)
        {
            throw std::invalid_argument(
                "Embedding dimensions must be greater than zero."
            );
        }

        if (rows >
            std::numeric_limits<std::size_t>::max() / columns)
        {
            throw std::overflow_error(
                "Embedding matrix size exceeds maximum size."
            );
        }

        return rows * columns;
    }
}

Embedding::Embedding(
    std::size_t vocabulary_size,
    std::size_t embedding_dim,
    std::uint32_t seed,
    std::optional<int> padding_idx)
        : weights_(
          std::vector<float>(
              checked_matrix_size(vocabulary_size, embedding_dim),
              0.0f),
          {vocabulary_size, embedding_dim}),
      gradients_(
          std::vector<float>(
              checked_matrix_size(vocabulary_size, embedding_dim),
              0.0f),
          {vocabulary_size, embedding_dim}),
      weights_parameter_{"embedding.weights", &weights_, &gradients_},
      vocabulary_size_(vocabulary_size),
      embedding_dim_(embedding_dim),
      padding_idx_(padding_idx)
{
    if (padding_idx_)
    {
        validate_token_id(*padding_idx_);
    }

    initialize_weights(seed);
}

Embedding::Embedding(const Embedding& other)
    : weights_(other.weights_),
      gradients_(other.gradients_),
      weights_parameter_{"embedding.weights", &weights_, &gradients_},
      vocabulary_size_(other.vocabulary_size_),
      embedding_dim_(other.embedding_dim_),
      padding_idx_(other.padding_idx_),
      input_cache_(other.input_cache_),
      cached_batch_size_(other.cached_batch_size_),
      cached_sequence_length_(other.cached_sequence_length_),
      forward_cache_valid_(other.forward_cache_valid_),
      cached_single_sequence_(other.cached_single_sequence_)
{
}
Embedding& Embedding::operator=(const Embedding& other)
{
    if (this == &other)
    {
        return *this;
    }

    Tensor copied_weights(other.weights_);
    Tensor copied_gradients(other.gradients_);
    std::vector<int> copied_input_cache(other.input_cache_);

    weights_ = std::move(copied_weights);
    gradients_ = std::move(copied_gradients);

    vocabulary_size_ = other.vocabulary_size_;
    embedding_dim_ = other.embedding_dim_;
    padding_idx_ = other.padding_idx_;

    input_cache_ = std::move(copied_input_cache);
    cached_batch_size_ = other.cached_batch_size_;
    cached_sequence_length_ = other.cached_sequence_length_;
    forward_cache_valid_ = other.forward_cache_valid_;
    cached_single_sequence_ = other.cached_single_sequence_;

    return *this;
}

Embedding::Embedding(Embedding&& other) //noexcept
    : weights_(std::move(other.weights_)),
      gradients_(std::move(other.gradients_)),
      weights_parameter_{"embedding.weights", &weights_, &gradients_},
      vocabulary_size_(other.vocabulary_size_),
      embedding_dim_(other.embedding_dim_),
      padding_idx_(std::move(other.padding_idx_)),
      input_cache_(std::move(other.input_cache_)),
      cached_batch_size_(other.cached_batch_size_),
      cached_sequence_length_(other.cached_sequence_length_),
      forward_cache_valid_(other.forward_cache_valid_),
      cached_single_sequence_(other.cached_single_sequence_)
{
    other.vocabulary_size_ = 0;
    other.embedding_dim_ = 0;
    other.padding_idx_.reset();
    other.cached_batch_size_ = 0;
    other.cached_sequence_length_ = 0;
    other.forward_cache_valid_ = false;
    other.cached_single_sequence_ = false;
}

Embedding& Embedding::operator=(Embedding&& other) //noexcept
{
    if (this == &other)
    {
        return *this;
    }

    weights_ = std::move(other.weights_);
    gradients_ = std::move(other.gradients_);

    vocabulary_size_ = other.vocabulary_size_;
    embedding_dim_ = other.embedding_dim_;
    padding_idx_ = std::move(other.padding_idx_);

    input_cache_ = std::move(other.input_cache_);
    cached_batch_size_ = other.cached_batch_size_;
    cached_sequence_length_ = other.cached_sequence_length_;
    forward_cache_valid_ = other.forward_cache_valid_;
    cached_single_sequence_ = other.cached_single_sequence_;

    other.vocabulary_size_ = 0;
    other.embedding_dim_ = 0;
    other.padding_idx_.reset();
    other.cached_batch_size_ = 0;
    other.cached_sequence_length_ = 0;
    other.forward_cache_valid_ = false;
    other.cached_single_sequence_ = false;

    return *this;
}

void Embedding::initialize_weights(std::uint32_t seed)
{
    std::mt19937 generator(seed);

    const float limit = std::sqrt(
        3.0f / static_cast<float>(embedding_dim_)
    );

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    std::vector<float> values(
        checked_matrix_size(vocabulary_size_, embedding_dim_)
    );

    for (float& value : values)
    {
        value = distribution(generator);
    }

    if (padding_idx_)
    {
        const std::size_t offset =
            static_cast<std::size_t>(*padding_idx_)
            * embedding_dim_;

        for (std::size_t d = 0; d < embedding_dim_; ++d)
        {
            values[offset + d] = 0.0f;
        }
    }

    weights_ = Tensor(
        std::move(values),
        {vocabulary_size_, embedding_dim_}
    );
}

void Embedding::validate_token_id(int token_id) const
{
    if (token_id < 0 ||
        static_cast<std::size_t>(token_id) >= vocabulary_size_)
    {
        throw std::out_of_range(
            "Embedding token ID is outside vocabulary range."
        );
    }
}

void Embedding::invalidate_forward_cache()
{
    input_cache_.clear();
    cached_batch_size_ = 0;
    cached_sequence_length_ = 0;
    forward_cache_valid_ = false;
    cached_single_sequence_ = false;
}

Tensor Embedding::forward(
    const std::vector<int>& token_ids
)
{
    Tensor batch_output = forward(
        std::vector<std::vector<int>>{token_ids}
    );

    try
    {
        Tensor result(
            batch_output.data(),
            {token_ids.size(), embedding_dim_}
        );

        cached_single_sequence_ = true;

        return result;
    }
    catch (...)
    {
        invalidate_forward_cache();
        throw;
    }
}

Tensor Embedding::forward(
    const std::vector<std::vector<int>>& batch
    )
    {

    invalidate_forward_cache();

    if (batch.empty())
    {
        throw std::invalid_argument(
            "Embedding batch cannot be empty."
        );
    }

    const std::size_t sequence_length = batch.front().size();

    if (sequence_length == 0)
    {
        throw std::invalid_argument(
            "Embedding sequence cannot be empty."
        );
    }

    for (const auto& sequence : batch)
    {
        if (sequence.size() != sequence_length)
        {
            throw std::invalid_argument(
                "All sequences in a batch must have equal length."
            );
        }

        for (const int token_id : sequence)
        {
            validate_token_id(token_id);
        }
    }

    if (batch.size() >
        std::numeric_limits<std::size_t>::max() / sequence_length)
    {
        throw std::overflow_error(
            "Embedding batch size exceeds maximum size."
        );
    }

    const std::size_t total_tokens =
        batch.size() * sequence_length;

    if (total_tokens >
        std::numeric_limits<std::size_t>::max() / embedding_dim_)
    {
        throw std::overflow_error(
            "Embedding output size exceeds maximum size."
        );
    }

    std::vector<int> flattened_ids;
    flattened_ids.reserve(total_tokens);

    std::vector<float> output;
    output.reserve(total_tokens * embedding_dim_);

    const auto& weight_data = weights_.data();

    for (const auto& sequence : batch)
    {
        for (const int token_id : sequence)
        {
            flattened_ids.push_back(token_id);

            const std::size_t offset =
                static_cast<std::size_t>(token_id)
                * embedding_dim_;

            for (std::size_t d = 0; d < embedding_dim_; ++d)
            {
                output.push_back(weight_data[offset + d]);
            }
        }
    }

    Tensor result(
        std::move(output),
        {batch.size(), sequence_length, embedding_dim_}
    );

    input_cache_ = std::move(flattened_ids);
    cached_batch_size_ = batch.size();
    cached_sequence_length_ = sequence_length;
    forward_cache_valid_ = true;
    cached_single_sequence_ = false;

    return result;
}


void Embedding::backward(
    const Tensor& output_gradients,
    bool accumulate
)
{
    if (!forward_cache_valid_)
    {
        throw std::logic_error(
            "Embedding backward requires a successful forward pass."
        );
    }

    const std::vector<std::size_t> expected_shape =
        cached_single_sequence_
            ? std::vector<std::size_t>{
                cached_sequence_length_,
                embedding_dim_
            }
            : std::vector<std::size_t>{
                cached_batch_size_,
                cached_sequence_length_,
                embedding_dim_
            };

    if (output_gradients.shape() != expected_shape)
    {
        throw std::invalid_argument(
            "Embedding output gradient shape mismatch."
        );
    }

    std::vector<float> next_gradients =
        accumulate
            ? gradients_.data()
            : std::vector<float>(
                gradients_.size(),
                0.0f
            );

    const auto& incoming = output_gradients.data();

    for (std::size_t token = 0;
         token < input_cache_.size();
         ++token)
    {
        const int token_id = input_cache_[token];

        if (padding_idx_ && token_id == *padding_idx_)
        {
            continue;
        }

        const std::size_t weight_offset =
            static_cast<std::size_t>(token_id)
            * embedding_dim_;

        const std::size_t gradient_offset =
            token * embedding_dim_;

        for (std::size_t d = 0; d < embedding_dim_; ++d)
        {
            const float updated =
                next_gradients[weight_offset + d]
                + incoming[gradient_offset + d];

            if (!std::isfinite(updated))
            {
                throw std::overflow_error(
                    "Embedding gradient became non-finite."
                );
            }

            next_gradients[weight_offset + d] = updated;
        }
    }

    gradients_ = Tensor(
        std::move(next_gradients),
        {vocabulary_size_, embedding_dim_}
    );
}


void Embedding::zero_grad()
{
    gradients_ = Tensor(
        std::vector<float>(
            checked_matrix_size(vocabulary_size_, embedding_dim_),
            0.0f
        ),
        {vocabulary_size_, embedding_dim_}
    );
}

void Embedding::apply_parameter_update(Tensor&& updated_weights)
{
    // Validate the expected weight shape.
    if (updated_weights.shape() !=
        std::vector<std::size_t>{vocabulary_size_, embedding_dim_}) {
        throw std::invalid_argument(
            "Updated embedding weights have an invalid shape"
        );
    }

    // Reject non-finite values before changing the current weights.
    for (const float value : updated_weights.data()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Updated embedding weights contain non-finite values"
            );
        }
    }

    // Prepare a separate copy so the update remains transactional.
    std::vector<float> updated_data = updated_weights.data();

    // Keep the padding row equal to zero.
    if (padding_idx_.has_value()) {
        const std::size_t padding_offset =
            static_cast<std::size_t>(*padding_idx_) * embedding_dim_;

        for (std::size_t i = 0; i < embedding_dim_; ++i) {
            updated_data[padding_offset + i] = 0.0f;
        }
    }

    // Construct the replacement before changing the current weights.
    Tensor validated_weights(
        std::move(updated_data),
        {vocabulary_size_, embedding_dim_}
    );

    weights_ = std::move(validated_weights);

    // Previous forward results are no longer valid.
    invalidate_forward_cache();
}

void Embedding::set_padding_idx(int padding_idx)
{
    validate_token_id(padding_idx);

    std::vector<float> next_weights = weights_.data();
    std::vector<float> next_gradients = gradients_.data();

    const auto clear_row =
        [this](std::vector<float>& values, int token_id)
        {
            const std::size_t offset =
                static_cast<std::size_t>(token_id)
                * embedding_dim_;

            for (std::size_t d = 0; d < embedding_dim_; ++d)
            {
                values[offset + d] = 0.0f;
            }
        };

    if (padding_idx_)
    {
        clear_row(next_weights, *padding_idx_);
        clear_row(next_gradients, *padding_idx_);
    }

    clear_row(next_weights, padding_idx);
    clear_row(next_gradients, padding_idx);

    Tensor updated_weights(
        std::move(next_weights),
        {vocabulary_size_, embedding_dim_}
    );

    Tensor updated_gradients(
        std::move(next_gradients),
        {vocabulary_size_, embedding_dim_}
    );

    weights_ = std::move(updated_weights);
    gradients_ = std::move(updated_gradients);

    padding_idx_ = padding_idx;

    invalidate_forward_cache();
}

void Embedding::disable_padding()
{
    padding_idx_.reset();
    invalidate_forward_cache();
}

std::optional<int> Embedding::padding_idx() const
{
    return padding_idx_;
}

const Tensor& Embedding::weights() const
{
    return weights_;
}

const Tensor& Embedding::gradients() const
{
    return gradients_;
}

std::size_t Embedding::vocabulary_size() const
{
    return vocabulary_size_;
}

std::size_t Embedding::embedding_dim() const
{
    return embedding_dim_;
}

std::vector<Parameter*> Embedding::parameters()
{
    return {&weights_parameter_};
}

Embedding::PreparedParameterUpdates
Embedding::prepare_parameter_updates(
    const std::vector<ParameterUpdate>& updates
) const
{
    if (updates.size() != 1)
    {
        throw std::invalid_argument(
            "Embedding expects exactly one parameter update."
        );
    }

    if (updates[0].name != weights_parameter_.name)
    {
        throw std::invalid_argument(
            "Embedding received an unknown parameter update."
        );
    }

    const Tensor& updated_weights = updates[0].value;

    if (updated_weights.shape() != weights_.shape())
    {
        throw std::invalid_argument(
            "Updated embedding weights have an invalid shape."
        );
    }

    for (float value : updated_weights.data())
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                "Updated embedding weights contain non-finite values."
            );
        }
    }

    std::vector<float> updated_data = updated_weights.data();

    if (padding_idx_.has_value())
    {
        const std::size_t padding_offset =
            static_cast<std::size_t>(*padding_idx_) * embedding_dim_;

        for (std::size_t i = 0; i < embedding_dim_; ++i)
        {
            updated_data[padding_offset + i] = 0.0f;
        }
    }

    return PreparedParameterUpdates{
        Tensor(std::move(updated_data), weights_.shape())
    };
}

    void Embedding::commit_parameter_updates(
        PreparedParameterUpdates&& prepared
    ) noexcept
    {
        weights_.swap(prepared.weights);
        invalidate_forward_cache();
    }

    void Embedding::apply_parameter_updates(
        const std::vector<ParameterUpdate>& updates
    )
    {
        auto prepared = prepare_parameter_updates(updates);
        commit_parameter_updates(std::move(prepared));
    }