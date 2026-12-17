//17-12-26


#include "TextContrastiveTrainer.h"

#include "Loss.h"

#include <cmath>
#include <stdexcept>
#include <optional>
#include <vector>

TextContrastiveTrainer::TextContrastiveTrainer(
    TextTokenizer& tokenizer,
    Vocabulary& vocabulary,
    Embedding& embedding,
    MeanPooling& pooling,
    TrainableOptimizer& optimizer
)
    : tokenizer_(tokenizer),
      vocabulary_(vocabulary),
      embedding_(embedding),
      pooling_(pooling),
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
    if (!std::isfinite(margin) || margin <= 0.0f)
    {
        throw std::invalid_argument(
            "Contrastive margin must be positive and finite."
        );
    }

    // Tokenize both texts before starting training.
    const std::vector<std::string> first_tokens =
        tokenizer_.tokenize(first_text);

    const std::vector<std::string> second_tokens =
        tokenizer_.tokenize(second_text);

    if (first_tokens.empty() || second_tokens.empty())
    {
        throw std::invalid_argument(
            "Contrastive training texts cannot be empty."
        );
    }

    // Convert tokens into vocabulary IDs.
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

    // Reset gradients before processing this pair.
    embedding_.zero_grad();

    // Forward pass for both texts.
    Tensor first_token_embeddings =
        embedding_.forward(first_ids);

    Tensor first_sentence_embedding =
        pooling_.forward(first_token_embeddings, first_ids, 0);

    Tensor second_token_embeddings =
        embedding_.forward(second_ids);

    Tensor second_sentence_embedding =
        pooling_.forward(second_token_embeddings, second_ids, 0);

    // Calculate contrastive loss and sentence gradients.
    const float loss = contrastive_loss(
        first_sentence_embedding,
        second_sentence_embedding,
        similar,
        margin
    );

    const ContrastiveGradients sentence_gradients =
        contrastive_loss_backward(
            first_sentence_embedding,
            second_sentence_embedding,
            similar,
            margin
        );

    // Backward pass for the first text.
    first_token_embeddings = embedding_.forward(first_ids);

    pooling_.forward(first_token_embeddings, first_ids, 0);

    Tensor first_token_gradients =
        pooling_.backward(sentence_gradients.first);

    embedding_.backward(first_token_gradients, false);

    // Backward pass for the second text.
    second_token_embeddings = embedding_.forward(second_ids);

    pooling_.forward(second_token_embeddings, second_ids, 0);

    Tensor second_token_gradients =
        pooling_.backward(sentence_gradients.second);

    embedding_.backward(second_token_gradients, true);

    // Update embedding parameters.
    optimizer_.step(embedding_);

    return loss;
}
