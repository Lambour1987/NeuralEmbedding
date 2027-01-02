//19-12-2026

#include "EmbeddingModelSerializer.h"
#include "TextEmbeddingModel.h"
#include "GRUEncoder.h"
#include "TextTokenizer.h"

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
    void test_gru_inference_preserved_after_save_load()
    {
        const std::string filepath =
            "test_gru_text_embedding_model.tmp";

        try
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

            GRUEncoder encoder(4, 42);

            const std::string text = "cat dog";

            TextTokenizer tokenizer;
            const auto tokens = tokenizer.tokenize(text);
            const auto tokenIds = vocabulary.encode(tokens);

            const Tensor expected = encoder.forward(
                embedding.forward(tokenIds),
                tokenIds,
                embedding.padding_idx()
            );

            EmbeddingModelSerializer serializer;

            serializer.save(
                embedding,
                vocabulary,
                static_cast<const TextEncoder&>(encoder),
                filepath
            );

            LoadedEmbeddingModel loaded =
                serializer.load(filepath);

            TextEmbeddingModel model(std::move(loaded));

            const Tensor actual = model.encode(text);

            assert(actual.shape() == expected.shape());
            assert(actual.data() == expected.data());

            std::remove(filepath.c_str());
        }
        catch (...)
        {
            std::remove(filepath.c_str());
            throw;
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
    test_gru_inference_preserved_after_save_load();
    
    std::cout
        << "All TextEmbeddingModel tests passed."
        << std::endl;

    return 0;
}