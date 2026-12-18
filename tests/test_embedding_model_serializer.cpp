//18-12-2026


#include "EmbeddingModelSerializer.h"
#include "TextTokenizer.h"
#include "MeanPooling.h"

#include <cstdio>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void check(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

Tensor create_sentence_embedding(
    const std::string& text,
    const Vocabulary& vocabulary,
    Embedding& embedding)
{
    TextTokenizer tokenizer;
    MeanPooling pooling;

    const std::vector<std::string> tokens =
        tokenizer.tokenize(text);

    const std::vector<int> token_ids =
        vocabulary.encode(tokens);

    const Tensor token_embeddings =
        embedding.forward(token_ids);

    return pooling.forward(
        token_embeddings,
        token_ids,
        0
    );
}

int main()
{
    const std::string filepath =
        "test_embedding_model.tmp";

    try
    {
        Vocabulary vocabulary;
        vocabulary.addToken("cat");
        vocabulary.addToken("dog");
        vocabulary.freeze();

        Embedding embedding(
            vocabulary.size(),
            3,
            42,
            0
        );

        Tensor weights(
            {
                0.0f, 0.0f, 0.0f,
                0.1f, 0.2f, 0.3f,
                0.4f, 0.5f, 0.6f,
                0.7f, 0.8f, 0.9f,
                1.0f, 1.1f, 1.2f,
                1.3f, 1.4f, 1.5f
            },
            {vocabulary.size(), 3}
        );

        embedding.apply_parameter_update(
            std::move(weights)
        );

            const Tensor original_sentence_embedding =
        create_sentence_embedding(
            "cat dog",
            vocabulary,
            embedding
        );

        EmbeddingModelSerializer serializer;

        serializer.save(
            embedding,
            vocabulary,
            filepath
        );

        LoadedEmbeddingModel loaded =
            serializer.load(filepath);

        check(
            loaded.vocabulary.size() == vocabulary.size(),
            "Loaded vocabulary size incorrect."
        );

        check(
            loaded.vocabulary.getId("cat") == 4,
            "Loaded vocabulary token ID incorrect."
        );

        check(
            loaded.vocabulary.isFrozen(),
            "Loaded vocabulary frozen state incorrect."
        );

        check(
            loaded.embedding.vocabulary_size() ==
                embedding.vocabulary_size(),
            "Loaded embedding vocabulary size incorrect."
        );

        check(
            loaded.embedding.embedding_dim() == 3,
            "Loaded embedding dimension incorrect."
        );

        check(
            loaded.embedding.padding_idx() ==
                embedding.padding_idx(),
            "Loaded padding index incorrect."
        );

        check(
            loaded.embedding.weights().data() ==
                embedding.weights().data(),
            "Loaded embedding weights differ from saved weights."
        );

        const Tensor loaded_sentence_embedding =
    create_sentence_embedding(
        "cat dog",
        loaded.vocabulary,
        loaded.embedding
    );

        check(
            loaded_sentence_embedding.data().size() ==
            original_sentence_embedding.data().size(),
            "Loaded sentence embedding has an unexpected size."
        );

        for (std::size_t i = 0;
            i < original_sentence_embedding.data().size();
            ++i)
        {
            check(
                std::abs(
                    original_sentence_embedding.data()[i] -
                    loaded_sentence_embedding.data()[i]
                ) < 1e-6f,
                "Sentence embedding changed after model reload."
            );
        }

        std::remove(filepath.c_str());

        std::cout
            << "All EmbeddingModelSerializer tests passed!\n";

        return 0;
    }
    catch (...)
    {
        std::remove(filepath.c_str());
        throw;
    }
}
