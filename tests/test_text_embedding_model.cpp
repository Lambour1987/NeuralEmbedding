//19-12-2026

#include "EmbeddingModelSerializer.h"
#include "TextEmbeddingModel.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <utility>

namespace
{
    void test_text_embedding_model_encode()
    {
        Vocabulary vocabulary;

        vocabulary.addToken("cat");
        vocabulary.addToken("dog");
        vocabulary.freeze();

        Embedding embedding(
            vocabulary.size(),
            4,
            42,
            0
        );

        EmbeddingModelSerializer serializer;

        const std::string filepath =
            "test_text_embedding_model.tmp";

        serializer.save(
            embedding,
            vocabulary,
            filepath
        );

        LoadedEmbeddingModel loaded_model =
            serializer.load(filepath);

        TextEmbeddingModel model(
            std::move(loaded_model)
        );

        const Tensor result = model.encode("cat dog");

        assert(result.shape().size() == 1);
        assert(result.shape()[0] == 4);

        for (float value : result.data())
        {
            assert(std::isfinite(value));
        }

        std::remove(filepath.c_str());
    }
}

int main()
{
    test_text_embedding_model_encode();

    std::cout
        << "All TextEmbeddingModel tests passed."
        << std::endl;

    return 0;
}