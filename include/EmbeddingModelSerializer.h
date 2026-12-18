//18-12-26

#pragma once

#include "Embedding.h"
#include "Vocabulary.h"

#include <string>
#include <utility>

struct LoadedEmbeddingModel
{
    Vocabulary vocabulary;
    Embedding embedding;

    LoadedEmbeddingModel(
        Vocabulary&& vocabulary,
        Embedding&& embedding
    )
        : vocabulary(std::move(vocabulary)),
          embedding(std::move(embedding))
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

    LoadedEmbeddingModel load(
        const std::string& filepath
    ) const;
};