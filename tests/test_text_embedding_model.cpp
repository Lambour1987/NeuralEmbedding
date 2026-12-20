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
#include <stdexcept>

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

                bool empty_text_rejected = false;

        try
        {
            model.encode("");
        }
        catch (const std::invalid_argument&)
        {
            empty_text_rejected = true;
        }

        assert(empty_text_rejected);

        bool whitespace_rejected = false;

        try
        {
            model.encode("   \t\n");
        }
        catch (const std::invalid_argument&)
        {
            whitespace_rejected = true;
        }

        assert(whitespace_rejected);

        std::remove(filepath.c_str());
    }
}

    void test_constructor_rejects_vocabulary_size_mismatch()
    {
        Vocabulary vocabulary;
        vocabulary.addToken("cat");

        Embedding embedding(
            vocabulary.size() + 1,
            4,
            42,
            0
        );

        LoadedEmbeddingModel loaded_model(
            std::move(vocabulary),
            std::move(embedding)
        );

        bool exception_thrown = false;

        try
        {
            TextEmbeddingModel model(std::move(loaded_model));
        }
        catch (const std::invalid_argument&)
        {
            exception_thrown = true;
        }

        assert(exception_thrown);
    }

    void test_constructor_rejects_padding_index_mismatch()
    {
        Vocabulary vocabulary;

        Embedding embedding(
            vocabulary.size(),
            4,
            42,
            1
        );

        LoadedEmbeddingModel loaded_model(
            std::move(vocabulary),
            std::move(embedding)
        );

        bool exception_thrown = false;

        try
        {
            TextEmbeddingModel model(std::move(loaded_model));
        }
        catch (const std::invalid_argument&)
        {
            exception_thrown = true;
        }

        assert(exception_thrown);
    }
    
int main()
{
    test_text_embedding_model_encode();
    test_constructor_rejects_vocabulary_size_mismatch();
    test_constructor_rejects_padding_index_mismatch();

    std::cout
        << "All TextEmbeddingModel tests passed."
        << std::endl;

    return 0;
}