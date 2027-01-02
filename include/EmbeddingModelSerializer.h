//18-12-26

#pragma once

#include "Embedding.h"
#include "ParameterUpdate.h"
#include "Vocabulary.h"
#include "TextEncoder.h"
#include "GRUEncoder.h"
#include "MeanPooling.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

enum class TextEncoderType : std::uint32_t
{
    MeanPooling = 0,
    GRU = 1
};

struct LoadedEmbeddingModel
{
    Vocabulary vocabulary;
    Embedding embedding;
    TextEncoderType encoder_type;
    std::size_t encoder_hidden_size;
    std::vector<ParameterUpdate> encoder_parameters;

    LoadedEmbeddingModel(
        Vocabulary&& vocabulary,
        Embedding&& embedding
    )
        : vocabulary(std::move(vocabulary)),
          embedding(std::move(embedding)),
          encoder_type(TextEncoderType::MeanPooling),
          encoder_hidden_size(0)
    {
    }
};

class EmbeddingModelSerializer
{
public:
    void save(
        const Embedding& embedding,
        const Vocabulary& vocabulary,
        const std::string& filepath
    ) const;

    void save(
        const Embedding& embedding,
        const Vocabulary& vocabulary,
        const TextEncoder& encoder,
        const std::string& filepath
    ) const;

    LoadedEmbeddingModel load(
        const std::string& filepath
    ) const;
};
