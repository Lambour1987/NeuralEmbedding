//12-12-2026


#pragma once

#include "Tensor.h"
#include "Trainable.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

class Embedding : public Trainable
{
public:

    struct PreparedParameterUpdates
    {
        Tensor weights;
    };

    Embedding(
        std::size_t vocabulary_size,
        std::size_t embedding_dim,
        std::uint32_t seed = 42,
        std::optional<int> padding_idx = 0
    );

    // Copy operations.
    Embedding(const Embedding& other);
    Embedding& operator=(const Embedding& other);

    // Move operations.
    Embedding(Embedding&& other); //noexcept;
    Embedding& operator=(Embedding&& other); //noexcept;

    // Convert token IDs into embedding vectors.
    Tensor forward(
        const std::vector<int>& token_ids
    );

    // Convert a batch of token sequences into embedding vectors.
    Tensor forward(
        const std::vector<std::vector<int>>& batch
    );

    // Calculate and accumulate embedding gradients.
    void backward(
        const Tensor& output_gradients,
        bool accumulate = false
    );

    // Reset all gradients to zero.
    void zero_grad();

    // Prepare validated updates without modifying the current weights.
    PreparedParameterUpdates prepare_parameter_updates(
        const std::vector<ParameterUpdate>& updates
    ) const;

    // Commit prepared updates without throwing.
    void commit_parameter_updates(
        PreparedParameterUpdates&& prepared
    ) noexcept;

    // Apply validated embedding weight updates.
    void apply_parameter_update(Tensor&& updated_weights);

    // Padding configuration.
    void set_padding_idx(int padding_idx);
    void disable_padding();

    std::optional<int> padding_idx() const;

    // Read-only access to parameters and gradients.
    const Tensor& weights() const;
    const Tensor& gradients() const;
    std::vector<Parameter*> parameters() override;

    void apply_parameter_updates(
    const std::vector<ParameterUpdate>& updates
    ) override;

    std::size_t vocabulary_size() const;
    std::size_t embedding_dim() const;

private:
    Tensor weights_;
    Tensor gradients_;
    Parameter weights_parameter_;

    std::size_t vocabulary_size_;
    std::size_t embedding_dim_;

    std::optional<int> padding_idx_;

    // Token IDs from the latest successful forward pass.
    std::vector<int> input_cache_;

    // Shape information from the latest forward pass.
    std::size_t cached_batch_size_ = 0;
    std::size_t cached_sequence_length_ = 0;
    bool forward_cache_valid_ = false;
    bool cached_single_sequence_ = false;

    // Internal functions.
    void initialize_weights(std::uint32_t seed);
    void validate_token_id(int token_id) const;
    void invalidate_forward_cache();

};
