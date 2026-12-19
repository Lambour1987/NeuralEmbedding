//19-12-2026

#pragma once

#include "EmbeddingModelSerializer.h"
#include "MeanPooling.h"
#include "Tensor.h"
#include "TextTokenizer.h"

#include <string>

class TextEmbeddingModel
{
public:
    explicit TextEmbeddingModel(
        LoadedEmbeddingModel&& model
    );

    Tensor encode(const std::string& text);

private:
    TextTokenizer tokenizer_;
    Vocabulary vocabulary_;
    Embedding embedding_;
    MeanPooling pooling_;
};