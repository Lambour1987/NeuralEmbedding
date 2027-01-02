//30-12-2026

#include "GRUEncoder.h"
#include "Initializers.h"

#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <array>
#include <unordered_map>

namespace
{
    Tensor make_xavier_weights(
        std::size_t size,
        std::uint32_t seed,
        std::uint32_t offset
    )
    {
        std::mt19937 generator(seed + offset);

        return initializers::xavier_initialize(
            size,
            size,
            generator
        ).first;
    }

    Tensor make_orthogonal_weights(
        std::size_t size,
        std::uint32_t seed,
        std::uint32_t offset
    )
    {
        std::mt19937 generator(seed + offset);
        std::normal_distribution<float> distribution(0.0f, 1.0f);

        std::vector<float> weights(size * size, 0.0f);
        std::vector<float> column(size);

        // Generate a random square matrix.
        for (float& value : weights)
        {
            value = distribution(generator);
        }

        // Orthogonalize its columns using Gram-Schmidt.
        for (std::size_t col = 0; col < size; ++col)
        {
            for (std::size_t row = 0; row < size; ++row)
            {
                column[row] = weights[row * size + col];
            }

            for (std::size_t previous = 0; previous < col; ++previous)
            {
                float projection = 0.0f;

                for (std::size_t row = 0; row < size; ++row)
                {
                    projection +=
                        column[row] *
                        weights[row * size + previous];
                }

                for (std::size_t row = 0; row < size; ++row)
                {
                    column[row] -=
                        projection *
                        weights[row * size + previous];
                }
            }

            float squared_norm = 0.0f;

            for (float value : column)
            {
                squared_norm += value * value;
            }

            const float norm = std::sqrt(squared_norm);

            if (!std::isfinite(norm) || norm < 1e-8f)
            {
                throw std::runtime_error(
                    "Orthogonal initialization failed."
                );
            }

            for (std::size_t row = 0; row < size; ++row)
            {
                weights[row * size + col] = column[row] / norm;
            }
        }

        return Tensor(
            std::move(weights),
            {size, size}
        );
    }

    Tensor make_zero_weights(std::size_t size)
    {
        return Tensor(
            std::vector<float>(size * size, 0.0f),
            {size, size}
        );
    }

    Tensor make_zero_bias(std::size_t size)
    {
        return Tensor(
            std::vector<float>(size, 0.0f),
            {size}
        );
    }
}

GRUEncoder::GRUEncoder(
    std::size_t hidden_size,
    std::uint32_t seed
)
    : hidden_size_(hidden_size),

      update_input_weights_(
          make_xavier_weights(hidden_size, seed, 1)
      ),
      update_recurrent_weights_(
          make_orthogonal_weights(hidden_size, seed, 2)
      ),
      update_bias_(make_zero_bias(hidden_size)),

      reset_input_weights_(
          make_xavier_weights(hidden_size, seed, 3)
      ),
      reset_recurrent_weights_(
          make_orthogonal_weights(hidden_size, seed, 4)
      ),
      reset_bias_(make_zero_bias(hidden_size)),

      candidate_input_weights_(
          make_xavier_weights(hidden_size, seed, 5)
      ),
      candidate_recurrent_weights_(
          make_orthogonal_weights(hidden_size, seed, 6)
      ),
      candidate_bias_(make_zero_bias(hidden_size)),

      update_input_gradients_(make_zero_weights(hidden_size)),
      update_recurrent_gradients_(make_zero_weights(hidden_size)),
      update_bias_gradients_(make_zero_bias(hidden_size)),

      reset_input_gradients_(make_zero_weights(hidden_size)),
      reset_recurrent_gradients_(make_zero_weights(hidden_size)),
      reset_bias_gradients_(make_zero_bias(hidden_size)),

      candidate_input_gradients_(make_zero_weights(hidden_size)),
      candidate_recurrent_gradients_(make_zero_weights(hidden_size)),
      candidate_bias_gradients_(make_zero_bias(hidden_size)),

      update_input_parameter_{
          "gru.update.input_weights",
          &update_input_weights_,
          &update_input_gradients_
      },
      update_recurrent_parameter_{
          "gru.update.recurrent_weights",
          &update_recurrent_weights_,
          &update_recurrent_gradients_
      },
      update_bias_parameter_{
          "gru.update.bias",
          &update_bias_,
          &update_bias_gradients_
      },

      reset_input_parameter_{
          "gru.reset.input_weights",
          &reset_input_weights_,
          &reset_input_gradients_
      },
      reset_recurrent_parameter_{
          "gru.reset.recurrent_weights",
          &reset_recurrent_weights_,
          &reset_recurrent_gradients_
      },
      reset_bias_parameter_{
          "gru.reset.bias",
          &reset_bias_,
          &reset_bias_gradients_
      },

      candidate_input_parameter_{
          "gru.candidate.input_weights",
          &candidate_input_weights_,
          &candidate_input_gradients_
      },
      candidate_recurrent_parameter_{
          "gru.candidate.recurrent_weights",
          &candidate_recurrent_weights_,
          &candidate_recurrent_gradients_
      },
        candidate_bias_parameter_{
            "gru.candidate.bias",
            &candidate_bias_,
            &candidate_bias_gradients_
        }
{
    if (hidden_size_ == 0)
    {
        throw std::invalid_argument(
            "GRU hidden size must be greater than zero."
        );
    }
}


Tensor GRUEncoder::forward(
    const Tensor& token_embeddings,
    const std::vector<int>& token_ids,
    std::optional<int> padding_idx
)
{
    const auto& shape = token_embeddings.shape();

    if (shape.size() != 2)
    {
        throw std::invalid_argument(
            "GRU input must be a rank-2 tensor."
        );
    }

    const std::size_t sequence_length = shape[0];
    const std::size_t input_size = shape[1];

    if (sequence_length == 0 || input_size == 0)
    {
        throw std::invalid_argument(
            "GRU input dimensions must be greater than zero."
        );
    }

    if (token_ids.size() != sequence_length)
    {
        throw std::invalid_argument(
            "GRU token IDs must match the sequence length."
        );
    }

    if (input_size != hidden_size_)
    {
        throw std::invalid_argument(
            "GRU input size must match its hidden size."
        );
    }

    const auto& input_data = token_embeddings.data();

    for (float value : input_data)
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                "GRU input contains a non-finite value."
            );
        }
    }

    auto sigmoid = [](float value)
    {
        if (value >= 0.0f)
        {
            return 1.0f / (1.0f + std::exp(-value));
        }

        const float exponential = std::exp(value);
        return exponential / (1.0f + exponential);
    };

    const std::size_t hidden_size = hidden_size_;

    std::vector<TimeStepCache> next_cache(sequence_length);
    std::vector<bool> next_valid_tokens(sequence_length, false);

    std::vector<float> hidden(hidden_size, 0.0f);

    auto calculate_gate =
        [&](const std::vector<float>& input,
            const std::vector<float>& previous_hidden,
            const Tensor& input_weights,
            const Tensor& recurrent_weights,
            const Tensor& bias,
            bool use_sigmoid)
    {
        std::vector<float> result(hidden_size, 0.0f);

        const auto& wx = input_weights.data();
        const auto& uh = recurrent_weights.data();
        const auto& b = bias.data();

        for (std::size_t row = 0; row < hidden_size; ++row)
        {
            float value = b[row];

            for (std::size_t col = 0; col < hidden_size; ++col)
            {
                value += wx[row * hidden_size + col] * input[col];
                value += uh[row * hidden_size + col] *
                         previous_hidden[col];
            }

            result[row] = use_sigmoid
                ? sigmoid(value)
                : std::tanh(value);

            if (!std::isfinite(result[row]))
            {
                throw std::runtime_error(
                    "GRU produced a non-finite gate value."
                );
            }
        }

        return result;
    };

    for (std::size_t time = 0; time < sequence_length; ++time)
    {
        if (padding_idx.has_value() &&
            token_ids[time] == *padding_idx)
        {
            continue;
        }

        next_valid_tokens[time] = true;

        const std::size_t input_offset = time * hidden_size;

        std::vector<float> input(
            input_data.begin() + input_offset,
            input_data.begin() + input_offset + hidden_size
        );

        const std::vector<float> previous_hidden = hidden;

        std::vector<float> update_gate = calculate_gate(
            input,
            previous_hidden,
            update_input_weights_,
            update_recurrent_weights_,
            update_bias_,
            true
        );

        std::vector<float> reset_gate = calculate_gate(
            input,
            previous_hidden,
            reset_input_weights_,
            reset_recurrent_weights_,
            reset_bias_,
            true
        );

        std::vector<float> reset_hidden(hidden_size);

        for (std::size_t i = 0; i < hidden_size; ++i)
        {
            reset_hidden[i] = reset_gate[i] * previous_hidden[i];
        }

        std::vector<float> candidate = calculate_gate(
            input,
            reset_hidden,
            candidate_input_weights_,
            candidate_recurrent_weights_,
            candidate_bias_,
            false
        );

        for (std::size_t i = 0; i < hidden_size; ++i)
        {
            hidden[i] =
                (1.0f - update_gate[i]) * candidate[i] +
                update_gate[i] * previous_hidden[i];

            if (!std::isfinite(hidden[i]))
            {
                throw std::runtime_error(
                    "GRU produced a non-finite hidden state."
                );
            }
        }
            next_cache[time] = TimeStepCache{
                std::move(input),
                previous_hidden,
                std::move(update_gate),
                std::move(reset_gate),
                std::move(reset_hidden),
                std::move(candidate),
                hidden,
            true
        };
    }

    bool has_valid_token = false;

    for (bool valid : next_valid_tokens)
    {
        if (valid)
        {
            has_valid_token = true;
            break;
        }
    }

    if (!has_valid_token)
    {
        throw std::invalid_argument(
            "GRU cannot process a sequence containing only padding."
        );
    }

        Tensor output(
            hidden,
            {hidden_size}
    );

    // Commit the forward cache only after successful computation.
    forward_cache_ = std::move(next_cache);
    valid_tokens_ = std::move(next_valid_tokens);
    input_size_ = input_size;
    forward_cache_valid_ = true;

    return output;
}


Tensor GRUEncoder::backward(
    const Tensor& sentence_gradient
)
{
    if (!forward_cache_valid_)
    {
        throw std::logic_error(
            "GRU backward requires a successful forward pass."
        );
    }

    if (sentence_gradient.shape() !=
        std::vector<std::size_t>{hidden_size_})
    {
        throw std::invalid_argument(
            "GRU sentence gradient has an incorrect shape."
        );
    }

    const auto& sentence_gradient_data = sentence_gradient.data();

    for (float value : sentence_gradient_data)
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                "GRU sentence gradient contains a non-finite value."
            );
        }
    }

    const std::size_t hidden_size = hidden_size_;
    const std::size_t sequence_length = forward_cache_.size();

    // Work on local copies so failed backward passes do not
    // partially modify the stored parameter gradients.
    std::vector<float> dWz = update_input_gradients_.data();
    std::vector<float> dUz = update_recurrent_gradients_.data();
    std::vector<float> dbz = update_bias_gradients_.data();

    std::vector<float> dWr = reset_input_gradients_.data();
    std::vector<float> dUr = reset_recurrent_gradients_.data();
    std::vector<float> dbr = reset_bias_gradients_.data();

    std::vector<float> dWn = candidate_input_gradients_.data();
    std::vector<float> dUn = candidate_recurrent_gradients_.data();
    std::vector<float> dbn = candidate_bias_gradients_.data();

    std::vector<float> input_gradients(
        sequence_length * input_size_,
        0.0f
    );

    std::vector<float> dh_next = sentence_gradient_data;

    const auto& Wz = update_input_weights_.data();
    const auto& Uz = update_recurrent_weights_.data();

    const auto& Wr = reset_input_weights_.data();
    const auto& Ur = reset_recurrent_weights_.data();

    const auto& Wn = candidate_input_weights_.data();
    const auto& Un = candidate_recurrent_weights_.data();

    for (std::size_t time = sequence_length; time-- > 0;)
    {
        if (!valid_tokens_[time])
        {
            continue;
        }

        const TimeStepCache& cache = forward_cache_[time];

        if (!cache.valid)
        {
            throw std::logic_error(
                "GRU forward cache is incomplete."
            );
        }

        const auto& x = cache.input;
        const auto& h_prev = cache.previous_hidden;
        const auto& z = cache.update_gate;
        const auto& r = cache.reset_gate;
        const auto& q = cache.reset_hidden;
        const auto& n = cache.candidate;

        std::vector<float> dh_prev(hidden_size, 0.0f);

        std::vector<float> dz(hidden_size, 0.0f);
        std::vector<float> dr(hidden_size, 0.0f);
        std::vector<float> dn(hidden_size, 0.0f);

        std::vector<float> da_z(hidden_size, 0.0f);
        std::vector<float> da_r(hidden_size, 0.0f);
        std::vector<float> da_n(hidden_size, 0.0f);

        // Derivatives through:
        // h = (1 - z) * n + z * h_prev
        for (std::size_t i = 0; i < hidden_size; ++i)
        {
            dn[i] = dh_next[i] * (1.0f - z[i]);
            dz[i] = dh_next[i] * (h_prev[i] - n[i]);

            dh_prev[i] += dh_next[i] * z[i];

            // Derivative through tanh(candidate pre-activation).
            da_n[i] = dn[i] * (1.0f - n[i] * n[i]);
        }

        // Candidate parameter gradients and input contribution.
        for (std::size_t row = 0; row < hidden_size; ++row)
        {
            dbn[row] += da_n[row];

            for (std::size_t col = 0; col < hidden_size; ++col)
            {
                dWn[row * hidden_size + col] +=
                    da_n[row] * x[col];

                dUn[row * hidden_size + col] +=
                    da_n[row] * q[col];
            }
        }

        // Gradient through q = r * h_prev.
        std::vector<float> dq(hidden_size, 0.0f);

        for (std::size_t col = 0; col < hidden_size; ++col)
        {
            for (std::size_t row = 0; row < hidden_size; ++row)
            {
                dq[col] +=
                    Un[row * hidden_size + col] * da_n[row];
            }

            dr[col] = dq[col] * h_prev[col];

            dh_prev[col] += dq[col] * r[col];
        }

        // Derivative through reset sigmoid.
        for (std::size_t i = 0; i < hidden_size; ++i)
        {
            da_r[i] = dr[i] * r[i] * (1.0f - r[i]);
        }

        // Reset gate parameter gradients.
        for (std::size_t row = 0; row < hidden_size; ++row)
        {
            dbr[row] += da_r[row];

            for (std::size_t col = 0; col < hidden_size; ++col)
            {
                dWr[row * hidden_size + col] +=
                    da_r[row] * x[col];

                dUr[row * hidden_size + col] +=
                    da_r[row] * h_prev[col];
            }
        }

        // Reset gate contribution to previous hidden state.
        for (std::size_t col = 0; col < hidden_size; ++col)
        {
            for (std::size_t row = 0; row < hidden_size; ++row)
            {
                dh_prev[col] +=
                    Ur[row * hidden_size + col] * da_r[row];
            }
        }

        // Derivative through update sigmoid.
        for (std::size_t i = 0; i < hidden_size; ++i)
        {
            da_z[i] = dz[i] * z[i] * (1.0f - z[i]);
        }

        // Update gate parameter gradients.
        for (std::size_t row = 0; row < hidden_size; ++row)
        {
            dbz[row] += da_z[row];

            for (std::size_t col = 0; col < hidden_size; ++col)
            {
                dWz[row * hidden_size + col] +=
                    da_z[row] * x[col];

                dUz[row * hidden_size + col] +=
                    da_z[row] * h_prev[col];
            }
        }

        // Update gate contribution to previous hidden state.
        for (std::size_t col = 0; col < hidden_size; ++col)
        {
            for (std::size_t row = 0; row < hidden_size; ++row)
            {
                dh_prev[col] +=
                    Uz[row * hidden_size + col] * da_z[row];
            }
        }

        // Gradient with respect to the original token embedding.
        const std::size_t input_offset = time * input_size_;

        for (std::size_t col = 0; col < hidden_size; ++col)
        {
            float dx = 0.0f;

            for (std::size_t row = 0; row < hidden_size; ++row)
            {
                dx += Wn[row * hidden_size + col] * da_n[row];
                dx += Wr[row * hidden_size + col] * da_r[row];
                dx += Wz[row * hidden_size + col] * da_z[row];
            }

            input_gradients[input_offset + col] = dx;
        }

        for (float value : dh_prev)
        {
            if (!std::isfinite(value))
            {
                throw std::runtime_error(
                    "GRU produced a non-finite hidden gradient."
                );
            }
        }

        dh_next = std::move(dh_prev);
    }

    // Validate all accumulated gradients before committing.
    const std::vector<std::vector<float>> all_gradients{
        dWz, dUz, dbz,
        dWr, dUr, dbr,
        dWn, dUn, dbn,
        input_gradients
    };

    for (const auto& gradients : all_gradients)
    {
        for (float value : gradients)
        {
            if (!std::isfinite(value))
            {
                throw std::runtime_error(
                    "GRU backward produced a non-finite gradient."
                );
            }
        }
    }

    // Construct all replacement tensors before modifying state.
    Tensor next_dWz(dWz, {hidden_size, hidden_size});
    Tensor next_dUz(dUz, {hidden_size, hidden_size});
    Tensor next_dbz(dbz, {hidden_size});

    Tensor next_dWr(dWr, {hidden_size, hidden_size});
    Tensor next_dUr(dUr, {hidden_size, hidden_size});
    Tensor next_dbr(dbr, {hidden_size});

    Tensor next_dWn(dWn, {hidden_size, hidden_size});
    Tensor next_dUn(dUn, {hidden_size, hidden_size});
    Tensor next_dbn(dbn, {hidden_size});

    Tensor result(
        input_gradients,
        {sequence_length, input_size_}
    );

    // Commit parameter gradients.
    update_input_gradients_ = std::move(next_dWz);
    update_recurrent_gradients_ = std::move(next_dUz);
    update_bias_gradients_ = std::move(next_dbz);

    reset_input_gradients_ = std::move(next_dWr);
    reset_recurrent_gradients_ = std::move(next_dUr);
    reset_bias_gradients_ = std::move(next_dbr);

    candidate_input_gradients_ = std::move(next_dWn);
    candidate_recurrent_gradients_ = std::move(next_dUn);
    candidate_bias_gradients_ = std::move(next_dbn);

    forward_cache_valid_ = false;

    return result;
}


void GRUEncoder::zero_grad()
{
    update_input_gradients_ = make_zero_weights(hidden_size_);
    update_recurrent_gradients_ = make_zero_weights(hidden_size_);
    update_bias_gradients_ = make_zero_bias(hidden_size_);

    reset_input_gradients_ = make_zero_weights(hidden_size_);
    reset_recurrent_gradients_ = make_zero_weights(hidden_size_);
    reset_bias_gradients_ = make_zero_bias(hidden_size_);

    candidate_input_gradients_ = make_zero_weights(hidden_size_);
    candidate_recurrent_gradients_ = make_zero_weights(hidden_size_);
    candidate_bias_gradients_ = make_zero_bias(hidden_size_);
}

std::vector<Parameter*> GRUEncoder::parameters()
{
    return {
        &update_input_parameter_,
        &update_recurrent_parameter_,
        &update_bias_parameter_,
        &reset_input_parameter_,
        &reset_recurrent_parameter_,
        &reset_bias_parameter_,
        &candidate_input_parameter_,
        &candidate_recurrent_parameter_,
        &candidate_bias_parameter_
    };
}

std::vector<ParameterUpdate> GRUEncoder::get_parameter_values() const
{
    return {
        {"gru.update.input_weights", update_input_weights_},
        {"gru.update.recurrent_weights", update_recurrent_weights_},
        {"gru.update.bias", update_bias_},

        {"gru.reset.input_weights", reset_input_weights_},
        {"gru.reset.recurrent_weights", reset_recurrent_weights_},
        {"gru.reset.bias", reset_bias_},

        {"gru.candidate.input_weights", candidate_input_weights_},
        {"gru.candidate.recurrent_weights", candidate_recurrent_weights_},
        {"gru.candidate.bias", candidate_bias_}
    };
}

GRUEncoder::PreparedParameterUpdates
GRUEncoder::prepare_parameter_updates(
    const std::vector<ParameterUpdate>& updates
) const
{
    if (updates.size() != 9)
    {
        throw std::invalid_argument(
            "GRUEncoder expects exactly nine parameter updates."
        );
    }

    const std::array<const Parameter*, 9> parameters = {
        &update_input_parameter_,
        &update_recurrent_parameter_,
        &update_bias_parameter_,
        &reset_input_parameter_,
        &reset_recurrent_parameter_,
        &reset_bias_parameter_,
        &candidate_input_parameter_,
        &candidate_recurrent_parameter_,
        &candidate_bias_parameter_
    };

    std::unordered_map<std::string, std::size_t> parameter_indices;

    for (std::size_t i = 0; i < parameters.size(); ++i)
    {
        parameter_indices.emplace(parameters[i]->name, i);
    }

    std::array<const Tensor*, 9> prepared_updates{};
    std::array<bool, 9> found{};

    for (const ParameterUpdate& update : updates)
    {
        const auto iterator = parameter_indices.find(update.name);

        if (iterator == parameter_indices.end())
        {
            throw std::invalid_argument(
                "Unknown GRU parameter update: " + update.name
            );
        }

        const std::size_t index = iterator->second;

        if (found[index])
        {
            throw std::invalid_argument(
                "Duplicate GRU parameter update: " + update.name
            );
        }

        if (update.value.shape() != parameters[index]->value->shape())
        {
            throw std::invalid_argument(
                "GRU parameter update has an incorrect shape: " +
                update.name
            );
        }

        for (float value : update.value.data())
        {
            if (!std::isfinite(value))
            {
                throw std::invalid_argument(
                    "GRU parameter update contains a non-finite value: " +
                    update.name
                );
            }
        }

        prepared_updates[index] = &update.value;
        found[index] = true;
    }

    for (std::size_t i = 0; i < found.size(); ++i)
    {
        if (!found[i])
        {
            throw std::invalid_argument(
                "Missing GRU parameter update: " + parameters[i]->name
            );
        }
    }

    std::array<Tensor, 9> new_values = {
        *prepared_updates[0],
        *prepared_updates[1],
        *prepared_updates[2],
        *prepared_updates[3],
        *prepared_updates[4],
        *prepared_updates[5],
        *prepared_updates[6],
        *prepared_updates[7],
        *prepared_updates[8]
    };

    return PreparedParameterUpdates{std::move(new_values)};
}

void GRUEncoder::commit_parameter_updates(
    PreparedParameterUpdates&& prepared
) noexcept
{
    const std::array<Parameter*, 9> parameters = {
        &update_input_parameter_,
        &update_recurrent_parameter_,
        &update_bias_parameter_,
        &reset_input_parameter_,
        &reset_recurrent_parameter_,
        &reset_bias_parameter_,
        &candidate_input_parameter_,
        &candidate_recurrent_parameter_,
        &candidate_bias_parameter_
    };

    for (std::size_t i = 0; i < parameters.size(); ++i)
    {
        parameters[i]->value->swap(prepared.values[i]);
    }

    forward_cache_valid_ = false;
}

void GRUEncoder::apply_parameter_updates(
    const std::vector<ParameterUpdate>& updates
)
{
    auto prepared = prepare_parameter_updates(updates);
    commit_parameter_updates(std::move(prepared));
}
