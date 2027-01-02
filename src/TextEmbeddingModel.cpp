//19-12-2026

#include "TextEmbeddingModel.h"

#include "GRUEncoder.h"
#include "MeanPooling.h"

#include <stdexcept>
#include <utility>

TextEmbeddingModel::TextEmbeddingModel(LoadedEmbeddingModel&& model)
    : vocabulary_(std::move(model.vocabulary)),
      embedding_(std::move(model.embedding))
{
        if (vocabulary_.size() != embedding_.vocabulary_size())
    {
        throw std::invalid_argument(
            "Vocabulary size does not match embedding size."
        );
    }

    if (embedding_.padding_idx().has_value() &&
        *embedding_.padding_idx() != 0)
    {
        throw std::invalid_argument(
            "Embedding padding index must be zero."
        );
    }

    switch (model.encoder_type)
    {
    case TextEncoderType::MeanPooling:
        encoder_ = std::make_unique<MeanPooling>();
        break;

    case TextEncoderType::GRU:
    {
        if (model.encoder_hidden_size != embedding_.embedding_dim())
        {
            throw std::invalid_argument(
                "GRU hidden size does not match embedding dimension."
            );
        }

        auto gru = std::make_unique<GRUEncoder>(
            model.encoder_hidden_size
        );

        gru->apply_parameter_updates(model.encoder_parameters);

        encoder_ = std::move(gru);
        break;
    }

    default:
        throw std::invalid_argument(
            "Unsupported text encoder type."
        );
    }
}

Tensor TextEmbeddingModel::encode(const std::string& text)
{
    const std::vector<std::string> tokens =
        tokenizer_.tokenize(text);

    const std::vector<int> tokenIds =
        vocabulary_.encode(tokens);

    const Tensor tokenEmbeddings =
        embedding_.forward(tokenIds);

    return encoder_->forward(
        tokenEmbeddings,
        tokenIds,
        embedding_.padding_idx()
    );
}
