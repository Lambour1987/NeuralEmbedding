//30-12-2026

#pragma once

#include "TrainableTextEncoder.h"

#include <cstddef>
#include <cstdint>
#include <vector>
#include <array>

class GRUEncoder : public TrainableTextEncoder
{
public:
    struct PreparedParameterUpdates
    {
        std::array<Tensor, 9> values;
    };
    explicit GRUEncoder(
        std::size_t hidden_size,
        std::uint32_t seed = 42
    );

    Tensor forward(
        const Tensor& token_embeddings,
        const std::vector<int>& token_ids,
        std::optional<int> padding_idx = 0
    ) override;

    Tensor backward(
        const Tensor& sentence_gradient
    ) override;

    // Backpropagates through the GRU sequence and returns
    // gradients for the original token embeddings.

    void zero_grad() override;

    std::vector<Parameter*> parameters() override;

    void apply_parameter_updates(
        const std::vector<ParameterUpdate>& updates
    ) override;

        PreparedParameterUpdates prepare_parameter_updates(
        const std::vector<ParameterUpdate>& updates
    ) const;

    void commit_parameter_updates(
        PreparedParameterUpdates&& prepared
    ) noexcept;

    std::vector<ParameterUpdate> get_parameter_values() const;

    std::size_t hidden_size() const noexcept
    {
        return hidden_size_;
    }

private:
    struct TimeStepCache
        {
            std::vector<float> input;
            std::vector<float> previous_hidden;
            std::vector<float> update_gate;
            std::vector<float> reset_gate;
            std::vector<float> reset_hidden;
            std::vector<float> candidate;
            std::vector<float> hidden;
            bool valid = false;
        };
        
    std::size_t hidden_size_;

    std::vector<TimeStepCache> forward_cache_;
    std::vector<bool> valid_tokens_;
    std::size_t input_size_ = 0;
    bool forward_cache_valid_ = false;

    Tensor update_input_weights_;
    Tensor update_recurrent_weights_;
    Tensor update_bias_;

    Tensor reset_input_weights_;
    Tensor reset_recurrent_weights_;
    Tensor reset_bias_;

    Tensor candidate_input_weights_;
    Tensor candidate_recurrent_weights_;
    Tensor candidate_bias_;

    Tensor update_input_gradients_;
    Tensor update_recurrent_gradients_;
    Tensor update_bias_gradients_;

    Tensor reset_input_gradients_;
    Tensor reset_recurrent_gradients_;
    Tensor reset_bias_gradients_;

    Tensor candidate_input_gradients_;
    Tensor candidate_recurrent_gradients_;
    Tensor candidate_bias_gradients_;

    Parameter update_input_parameter_;
    Parameter update_recurrent_parameter_;
    Parameter update_bias_parameter_;

    Parameter reset_input_parameter_;
    Parameter reset_recurrent_parameter_;
    Parameter reset_bias_parameter_;

    Parameter candidate_input_parameter_;
    Parameter candidate_recurrent_parameter_;
    Parameter candidate_bias_parameter_;


};

