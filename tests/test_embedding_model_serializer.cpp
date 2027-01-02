//18-12-2026


#include "EmbeddingModelSerializer.h"
#include "TextTokenizer.h"
#include "MeanPooling.h"
#include "GRUEncoder.h"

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
#include <filesystem>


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


void test_gru_encoder_roundtrip()
{
    const std::string filepath =
        "test_gru_embedding_model.tmp";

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

        GRUEncoder originalEncoder(3, 42);

        EmbeddingModelSerializer serializer;

        serializer.save(
            embedding,
            vocabulary,
            static_cast<const TextEncoder&>(originalEncoder),
            filepath
        );

        LoadedEmbeddingModel loaded =
            serializer.load(filepath);

        check(
            loaded.encoder_type == TextEncoderType::GRU,
            "Loaded encoder type is not GRU."
        );

        check(
            loaded.encoder_hidden_size == 3,
            "Loaded GRU hidden size is incorrect."
        );

        const auto originalParameters =
            originalEncoder.get_parameter_values();

        check(
            loaded.encoder_parameters.size() ==
                originalParameters.size(),
            "Loaded GRU parameter count is incorrect."
        );

        for (std::size_t i = 0;
            i < originalParameters.size();
            ++i)
        {
            check(
                loaded.encoder_parameters[i].name ==
                    originalParameters[i].name,
                "Loaded GRU parameter name differs."
            );

            check(
                loaded.encoder_parameters[i].value.shape() ==
                    originalParameters[i].value.shape(),
                "Loaded GRU parameter shape differs."
            );

            check(
                loaded.encoder_parameters[i].value.data() ==
                    originalParameters[i].value.data(),
                "Loaded GRU parameter values differ."
            );
        }

        GRUEncoder loadedEncoder(
            loaded.encoder_hidden_size
        );

        loadedEncoder.apply_parameter_updates(
            loaded.encoder_parameters
        );

        TextTokenizer tokenizer;

        const auto tokens = tokenizer.tokenize("cat dog");
        const auto tokenIds = vocabulary.encode(tokens);

        const Tensor originalOutput = originalEncoder.forward(
            embedding.forward(tokenIds),
            tokenIds,
            embedding.padding_idx()
        );

        const Tensor loadedOutput = loadedEncoder.forward(
            loaded.embedding.forward(tokenIds),
            tokenIds,
            loaded.embedding.padding_idx()
        );

        check(
            originalOutput.data() == loadedOutput.data(),
            "GRU output changed after saving and loading."
        );

        std::remove(filepath.c_str());
    }
    catch (...)
    {
        std::remove(filepath.c_str());
        throw;
    }
}


void test_legacy_v1_model_loads_as_mean_pooling()
{
    const std::string filepath =
        "test_legacy_v1_embedding_model.tmp";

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

        // Save a valid model first.
        serializer.save(
            embedding,
            vocabulary,
            filepath
        );

        // Change the version to v1 and remove v2 encoder metadata.
        {
            std::fstream file(
                filepath,
                std::ios::binary |
                std::ios::in |
                std::ios::out
            );

            check(
                static_cast<bool>(file),
                "Could not open model for legacy conversion."
            );

            constexpr std::streamoff versionOffset =
                sizeof("NEURAL_EMBEDDING_MODEL") - 1;

            const std::uint32_t legacyVersion = 1;

            file.seekp(versionOffset);
            file.write(
                reinterpret_cast<const char*>(&legacyVersion),
                sizeof(legacyVersion)
            );

            file.close();

            check(
                !file.fail(),
                "Could not write legacy model version."
            );
        }

        // Remove the v2 encoder metadata.
        // For MeanPooling this consists of 16 bytes:
        // encoder type (4), hidden size (8), parameter count (4).
        const auto fileSize =
            std::filesystem::file_size(filepath);

        check(
            fileSize >= 16,
            "Legacy model file is unexpectedly small."
        );

        std::filesystem::resize_file(
            filepath,
            fileSize - 16
        );

        LoadedEmbeddingModel loaded =
            serializer.load(filepath);

        check(
            loaded.encoder_type == TextEncoderType::MeanPooling,
            "Legacy v1 model did not default to MeanPooling."
        );

        check(
            loaded.encoder_hidden_size == 0,
            "Legacy v1 model has an unexpected encoder hidden size."
        );

        check(
            loaded.encoder_parameters.empty(),
            "Legacy v1 model unexpectedly contains encoder parameters."
        );

        check(
            loaded.embedding.weights().data() ==
                embedding.weights().data(),
            "Legacy v1 model embedding weights changed."
        );

        std::remove(filepath.c_str());
    }
    catch (...)
    {
        std::remove(filepath.c_str());
        throw;
    }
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

        test_gru_encoder_roundtrip();
        test_legacy_v1_model_loads_as_mean_pooling();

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
