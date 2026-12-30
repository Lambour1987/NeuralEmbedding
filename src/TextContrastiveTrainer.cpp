//17-12-26


#include "TextContrastiveTrainer.h"
#include "TrainableTextEncoder.h"
#include "GRUEncoder.h"

#include "Loss.h"

#include <cmath>
#include <stdexcept>
#include <optional>
#include <vector>
#include <utility>

namespace
{
    class CombinedTextTrainable : public Trainable
    {
    public:
        CombinedTextTrainable(
            Embedding& embedding,
            TrainableTextEncoder* encoder
        )
            : embedding_(embedding),
              encoder_(encoder)
        {
        }

        std::vector<Parameter*> parameters() override
        {
            std::vector<Parameter*> result = embedding_.parameters();

            if (encoder_ != nullptr)
            {
                const auto encoder_parameters = encoder_->parameters();

                result.insert(
                    result.end(),
                    encoder_parameters.begin(),
                    encoder_parameters.end()
                );
            }

            return result;
        }

        void apply_parameter_updates(
            const std::vector<ParameterUpdate>& updates
        ) override
        {
            const auto embedding_parameters = embedding_.parameters();

            std::vector<ParameterUpdate> embedding_updates;
            std::vector<ParameterUpdate> encoder_updates;

            for (const ParameterUpdate& update : updates)
            {
                bool matched = false;

                for (const Parameter* parameter : embedding_parameters)
                {
                    if (parameter->name == update.name)
                    {
                        embedding_updates.push_back(update);
                        matched = true;
                        break;
                    }
                }

                if (matched)
                {
                    continue;
                }

                if (encoder_ != nullptr)
                {
                    const auto encoder_parameters = encoder_->parameters();

                    for (const Parameter* parameter : encoder_parameters)
                    {
                        if (parameter->name == update.name)
                        {
                            encoder_updates.push_back(update);
                            matched = true;
                            break;
                        }
                    }
                }

                if (!matched)
                {
                    throw std::invalid_argument(
                        "Unknown combined model parameter: " + update.name
                    );
                }
            }

            // Prepare both modules before modifying either one.
            auto prepared_embedding =
                embedding_.prepare_parameter_updates(embedding_updates);

            if (encoder_ != nullptr)
            {
                auto* gru = dynamic_cast<GRUEncoder*>(encoder_);

                if (gru == nullptr)
                {
                    throw std::invalid_argument(
                        "Unsupported trainable text encoder."
                    );
                }

                auto prepared_encoder =
                    gru->prepare_parameter_updates(encoder_updates);

                // Both commits are noexcept.
                embedding_.commit_parameter_updates(
                    std::move(prepared_embedding)
                );

                gru->commit_parameter_updates(
                    std::move(prepared_encoder)
                );
            }
            else
            {
                embedding_.commit_parameter_updates(
                    std::move(prepared_embedding)
                );
            }
        }

    private:
        Embedding& embedding_;
        TrainableTextEncoder* encoder_;
    };
}

TextContrastiveTrainer::TextContrastiveTrainer(
    TextTokenizer& tokenizer,
    Vocabulary& vocabulary,
    Embedding& embedding,
    TextEncoder& encoder,
    TrainableOptimizer& optimizer
)
    : tokenizer_(tokenizer),
      vocabulary_(vocabulary),
      embedding_(embedding),
      encoder_(encoder),
      optimizer_(optimizer)
{
    if (!vocabulary_.isFrozen())
    {
        throw std::invalid_argument(
            "TextContrastiveTrainer requires a frozen vocabulary."
        );
    }

    if (vocabulary_.size() != embedding_.vocabulary_size())
    {
        throw std::invalid_argument(
            "Vocabulary size must match embedding vocabulary size."
        );
    }

    if (embedding_.embedding_dim() == 0)
    {
        throw std::invalid_argument(
            "Embedding dimension must be greater than zero."
        );
    }

    if (embedding_.padding_idx() != std::optional<int>{0})
    {
        throw std::invalid_argument(
            "TextContrastiveTrainer requires padding index 0."
        );
    }
}

float TextContrastiveTrainer::train_step(
    const std::string& first_text,
    const std::string& second_text,
    bool similar,
    float margin
)
{
    const ContrastiveExample example{
        first_text,
        second_text,
        similar
    };

    return train_batch(
        std::vector<ContrastiveExample>{example},
        margin
    );
}

float TextContrastiveTrainer::train_batch(
    const std::vector<ContrastiveExample>& examples,
    float margin
)
{
    if (!std::isfinite(margin) || margin <= 0.0f)
    {
        throw std::invalid_argument(
            "Contrastive margin must be positive and finite."
        );
    }

    if (examples.empty())
    {
        throw std::invalid_argument(
            "Contrastive training batch cannot be empty."
        );
    }

    // Validate all examples before changing gradients.
    for (const ContrastiveExample& example : examples)
    {
        const std::vector<std::string> first_tokens =
            tokenizer_.tokenize(example.first_text);

        const std::vector<std::string> second_tokens =
            tokenizer_.tokenize(example.second_text);

        if (first_tokens.empty() || second_tokens.empty())
        {
            throw std::invalid_argument(
                "Contrastive training texts cannot be empty."
            );
        }

        const std::vector<int> first_ids =
            vocabulary_.encode(first_tokens);

        const std::vector<int> second_ids =
            vocabulary_.encode(second_tokens);

        if (first_ids.empty() || second_ids.empty())
        {
            throw std::invalid_argument(
                "Contrastive training sequences cannot be empty."
            );
        }
    }

    // Reset gradients once for the entire batch.
    embedding_.zero_grad();

    if (auto* trainable_encoder =
        dynamic_cast<TrainableTextEncoder*>(&encoder_))
    {
        trainable_encoder->zero_grad();
    }

    const float gradient_scale =
        1.0f / static_cast<float>(examples.size());

    float total_loss = 0.0f;

    // Process every example and accumulate its gradients.
    for (const ContrastiveExample& example : examples)
    {
        total_loss += process_example(
            example,
            margin,
            gradient_scale
        );
    }

    // Update parameters once using the averaged gradients.
    auto* trainable_encoder =
    dynamic_cast<TrainableTextEncoder*>(&encoder_);

    CombinedTextTrainable combined_model(
    embedding_,
    trainable_encoder
);

optimizer_.step(combined_model);

    return total_loss / static_cast<float>(examples.size());
}

float TextContrastiveTrainer::process_example(
    const ContrastiveExample& example,
    float margin,
    float gradient_scale
)
{
    // Tokenize both texts.
    const std::vector<std::string> first_tokens =
        tokenizer_.tokenize(example.first_text);

    const std::vector<std::string> second_tokens =
        tokenizer_.tokenize(example.second_text);

    // Convert tokens into vocabulary IDs.
    const std::vector<int> first_ids =
        vocabulary_.encode(first_tokens);

    const std::vector<int> second_ids =
        vocabulary_.encode(second_tokens);

    // Forward pass for both texts.
    Tensor first_token_embeddings =
        embedding_.forward(first_ids);

    Tensor first_sentence_embedding =
        encoder_.forward(first_token_embeddings, first_ids, 0);

    Tensor second_token_embeddings =
        embedding_.forward(second_ids);

    Tensor second_sentence_embedding =
        encoder_.forward(second_token_embeddings, second_ids, 0);

    // Calculate contrastive loss and sentence gradients.
    const float loss = contrastive_loss(
        first_sentence_embedding,
        second_sentence_embedding,
        example.similar,
        margin
    );

    const ContrastiveGradients sentence_gradients =
        contrastive_loss_backward(
            first_sentence_embedding,
            second_sentence_embedding,
            example.similar,
            margin
        );

    // Scale sentence gradients for minibatch averaging.
    std::vector<float> first_scaled_data =
        sentence_gradients.first.data();

    std::vector<float> second_scaled_data =
        sentence_gradients.second.data();

    for (float& value : first_scaled_data)
    {
        value *= gradient_scale;
    }

    for (float& value : second_scaled_data)
    {
        value *= gradient_scale;
    }

    const Tensor first_scaled_gradient(
        std::move(first_scaled_data),
        sentence_gradients.first.shape()
    );

    const Tensor second_scaled_gradient(
        std::move(second_scaled_data),
        sentence_gradients.second.shape()
    );

    // Backward pass for the first text.
    first_token_embeddings = embedding_.forward(first_ids);

    encoder_.forward(first_token_embeddings, first_ids, 0);

    Tensor first_token_gradients =
        encoder_.backward(first_scaled_gradient);

    embedding_.backward(first_token_gradients, true);

    // Backward pass for the second text.
    second_token_embeddings = embedding_.forward(second_ids);

    encoder_.forward(second_token_embeddings, second_ids, 0);

    Tensor second_token_gradients =
        encoder_.backward(second_scaled_gradient);

    embedding_.backward(second_token_gradients, true);

    return loss;
}
