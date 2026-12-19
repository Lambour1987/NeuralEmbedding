//19-12-2026

#include "TextEmbeddingModel.h"

#include <utility>
#include <vector>

TextEmbeddingModel::TextEmbeddingModel(LoadedEmbeddingModel&& model)
    : vocabulary_(std::move(model.vocabulary)),
      embedding_(std::move(model.embedding))
{
}

Tensor TextEmbeddingModel::encode(const std::string& text)
{
    const std::vector<std::string> tokens =
        tokenizer_.tokenize(text);

    const std::vector<int> token_ids =
        vocabulary_.encode(tokens);

    const Tensor token_embeddings =
        embedding_.forward(token_ids);

    return pooling_.forward(
        token_embeddings,
        token_ids,
        embedding_.padding_idx()
    );
}
