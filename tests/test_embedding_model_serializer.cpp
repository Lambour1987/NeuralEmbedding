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
#include <cstdint>
#include <fstream>
#define NOMINMAX
#include <Windows.h>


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

void test_load_rejects_padding_index_mismatch()
{
    const std::string filepath =
        "test_embedding_model_invalid_padding.tmp";

    try
    {
        Vocabulary vocabulary;
        vocabulary.addToken("cat");
        vocabulary.freeze();

        Embedding embedding(
            vocabulary.size(),
            3,
            42,
            0
        );

        EmbeddingModelSerializer serializer;

        serializer.save(
            embedding,
            vocabulary,
            filepath
        );

        constexpr char modelMagic[] =
            "NEURAL_EMBEDDING_MODEL";

        std::fstream file(
            filepath,
            std::ios::binary |
            std::ios::in |
            std::ios::out
        );

        if (!file)
        {
            throw std::runtime_error(
                "Could not open model file for modification."
            );
        }

        const std::streamoff vocabularyLengthOffset =
            static_cast<std::streamoff>(
                sizeof(modelMagic) - 1 +
                sizeof(std::uint32_t)
            );

        file.seekg(vocabularyLengthOffset);

        std::uint64_t vocabularyLength = 0;

        file.read(
            reinterpret_cast<char*>(&vocabularyLength),
            sizeof(vocabularyLength)
        );

        if (!file)
        {
            throw std::runtime_error(
                "Could not read vocabulary length from model file."
            );
        }

        const std::streamoff paddingIndexOffset =
            vocabularyLengthOffset +
            static_cast<std::streamoff>(sizeof(std::uint64_t)) +
            static_cast<std::streamoff>(vocabularyLength) +
            static_cast<std::streamoff>(
                2 * sizeof(std::uint64_t)
            );

        file.seekp(paddingIndexOffset);

        const std::int32_t invalidPaddingIndex = 2;

        file.write(
            reinterpret_cast<const char*>(&invalidPaddingIndex),
            sizeof(invalidPaddingIndex)
        );

        if (!file)
        {
            throw std::runtime_error(
                "Could not modify padding index in model file."
            );
        }

        file.close();

        bool rejected = false;

        try
        {
            LoadedEmbeddingModel loaded =
                serializer.load(filepath);
        }
        catch (const std::runtime_error&)
        {
            rejected = true;
        }

        check(
            rejected,
            "Serializer accepted a padding index that does not match the vocabulary."
        );

        std::remove(filepath.c_str());
    }
    catch (...)
    {
        std::remove(filepath.c_str());
        throw;
    }
}
void test_failed_save_preserves_existing_model()
{
    const std::string filepath =
        "test_transactional_embedding_model.bin";

    Vocabulary vocabulary;
    vocabulary.addToken("cat");
    vocabulary.freeze();

    Embedding originalEmbedding(vocabulary.size(), 2, 0);
    EmbeddingModelSerializer serializer;

    serializer.save(originalEmbedding, vocabulary, filepath);

    Embedding replacementEmbedding(vocabulary.size(), 2, 0);

    HANDLE fileHandle = CreateFileA(
        filepath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );

    check(
        fileHandle != INVALID_HANDLE_VALUE,
        "Could not open model file with restricted sharing."
    );

    bool saveRejected = false;

    try
    {
        serializer.save(replacementEmbedding, vocabulary, filepath);
    }
    catch (const std::runtime_error&)
    {
        saveRejected = true;
    }

    CloseHandle(fileHandle);

    check(
        saveRejected,
        "Saving should fail when the existing model file cannot be replaced."
    );

    const LoadedEmbeddingModel loadedModel =
        serializer.load(filepath);

    check(
        loadedModel.embedding.weights().data() ==
            originalEmbedding.weights().data(),
        "Failed save should preserve the original model weights."
    );

    std::remove(filepath.c_str());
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

        test_load_rejects_padding_index_mismatch();
        test_failed_save_preserves_existing_model();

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
