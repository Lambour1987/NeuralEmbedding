//19-12-2026
//2-1-2027: Volledig vervangen

#pragma once

#include "EmbeddingModelSerializer.h"
#include "TextEncoder.h"
#include "TextTokenizer.h"

#include <memory>
#include <string>

class TextEmbeddingModel
{
public:
    explicit TextEmbeddingModel(LoadedEmbeddingModel&& model);

    Tensor encode(const std::string& text);

private:
    TextTokenizer tokenizer_;
    Vocabulary vocabulary_;
    Embedding embedding_;
    std::unique_ptr<TextEncoder> encoder_;
};