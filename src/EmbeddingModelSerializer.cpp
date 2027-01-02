//18-12-26


#include "EmbeddingModelSerializer.h"
#include "GRUEncoder.h"
#include "MeanPooling.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#define NOMINMAX
#include <Windows.h>

namespace
{
    constexpr char MODEL_MAGIC[] = "NEURAL_EMBEDDING_MODEL";
    constexpr std::uint32_t MODEL_VERSION = 2;
    constexpr std::uint32_t LEGACY_MODEL_VERSION = 1;

    template <typename T>
    void write_value(std::ostream& stream, const T& value)
    {
        stream.write(
            reinterpret_cast<const char*>(&value),
            static_cast<std::streamsize>(sizeof(T))
        );

        if (!stream)
        {
            throw std::runtime_error(
                "Failed to write embedding model data."
            );
        }
    }

    template <typename T>
    T read_value(std::istream& stream)
    {
        T value{};

        stream.read(
            reinterpret_cast<char*>(&value),
            static_cast<std::streamsize>(sizeof(T))
        );

        if (!stream)
        {
            throw std::runtime_error(
                "Incomplete embedding model file."
            );
        }

        return value;
    }

    std::size_t checked_size(
        std::uint64_t value,
        const char* error_message)
    {
        if (value == 0 ||
            value > static_cast<std::uint64_t>(
                std::numeric_limits<std::size_t>::max()))
        {
            throw std::runtime_error(error_message);
        }

        return static_cast<std::size_t>(value);
    }

        void replace_model_file(
            const std::string& temporaryPath,
            const std::string& targetPath
        )
        {
            if (!MoveFileExA(
                temporaryPath.c_str(),
                targetPath.c_str(),
                MOVEFILE_REPLACE_EXISTING |
                MOVEFILE_WRITE_THROUGH))
            {
                const DWORD error = GetLastError();

                throw std::runtime_error(
                    "Could not replace embedding model file. Windows error: " +
                    std::to_string(error)
                );
            }
        }

        std::string create_temporary_model_path(
        const std::string& targetPath
    )
    {
        const std::size_t separator =
            targetPath.find_last_of("\\/");

        std::string directory = ".";

        if (separator != std::string::npos)
        {
            directory = targetPath.substr(0, separator + 1);
        }

        char temporaryPath[MAX_PATH]{};

        if (GetTempFileNameA(
            directory.c_str(),
            "nem",
            0,
            temporaryPath) == 0)
        {
            const DWORD error = GetLastError();

            throw std::runtime_error(
                "Could not create temporary embedding model file. Windows error: " +
                std::to_string(error)
            );
        }

        return temporaryPath;
    }
}

void EmbeddingModelSerializer::save(
    const Embedding& embedding,
    const Vocabulary& vocabulary,
    const std::string& filepath
) const
{
    MeanPooling encoder;

    save(
        embedding,
        vocabulary,
        static_cast<const TextEncoder&>(encoder),
        filepath
    );
}

void EmbeddingModelSerializer::save(
    const Embedding& embedding,
    const Vocabulary& vocabulary,
    const TextEncoder& encoder,
    const std::string& filepath
) const
{
    if (!vocabulary.isFrozen())
    {
        throw std::invalid_argument(
            "Cannot save an embedding model with an unfrozen vocabulary."
        );
    }

    if (vocabulary.size() != embedding.vocabulary_size())
    {
        throw std::invalid_argument(
            "Vocabulary size does not match embedding size."
        );
    }

    TextEncoderType encoderType;
    std::size_t hiddenSize = 0;
    std::vector<ParameterUpdate> encoderParameters;

    if (dynamic_cast<const MeanPooling*>(&encoder) != nullptr)
    {
        encoderType = TextEncoderType::MeanPooling;
    }
    else if (const auto* gru = dynamic_cast<const GRUEncoder*>(&encoder))
    {
        encoderType = TextEncoderType::GRU;
        hiddenSize = gru->hidden_size();

        if (hiddenSize != embedding.embedding_dim())
        {
            throw std::invalid_argument(
                "GRU hidden size does not match embedding dimension."
            );
        }

        encoderParameters = gru->get_parameter_values();

        if (encoderParameters.size() != 9)
        {
            throw std::invalid_argument(
                "GRU encoder must contain exactly nine parameters."
            );
        }
    }
    else
    {
        throw std::invalid_argument(
            "Unsupported text encoder type."
        );
    }

    std::stringstream vocabularyStream(
        std::ios::in | std::ios::out | std::ios::binary
    );

    vocabulary.save(vocabularyStream);

    const std::string vocabularyData = vocabularyStream.str();

    if (vocabularyData.size() >
        static_cast<std::size_t>(
            std::numeric_limits<std::streamsize>::max()))
    {
        throw std::runtime_error(
            "Vocabulary data is too large to write."
        );
    }

    const std::string temporaryPath =
        create_temporary_model_path(filepath);

    try
    {
        std::ofstream file(
            temporaryPath,
            std::ios::binary | std::ios::trunc
        );

        if (!file)
        {
            throw std::runtime_error(
                "Could not open temporary embedding model file for writing."
            );
        }

        file.write(MODEL_MAGIC, sizeof(MODEL_MAGIC) - 1);

        write_value(file, MODEL_VERSION);

        write_value(
            file,
            static_cast<std::uint64_t>(vocabularyData.size())
        );

        file.write(
            vocabularyData.data(),
            static_cast<std::streamsize>(vocabularyData.size())
        );

        const auto& weights = embedding.weights();

        write_value(
            file,
            static_cast<std::uint64_t>(embedding.vocabulary_size())
        );

        write_value(
            file,
            static_cast<std::uint64_t>(embedding.embedding_dim())
        );

        const std::int32_t paddingIndex =
            embedding.padding_idx().has_value()
                ? static_cast<std::int32_t>(*embedding.padding_idx())
                : -1;

        write_value(file, paddingIndex);

        for (const float weight : weights.data())
        {
            write_value(file, weight);
        }

        // Encoder metadata
        write_value(
            file,
            static_cast<std::uint32_t>(encoderType)
        );

        write_value(
            file,
            static_cast<std::uint64_t>(hiddenSize)
        );

        write_value(
            file,
            static_cast<std::uint32_t>(encoderParameters.size())
        );

        // Encoder parameters
        for (const ParameterUpdate& parameter : encoderParameters)
        {
            if (parameter.name.empty() ||
                parameter.name.size() >
                    static_cast<std::size_t>(
                        std::numeric_limits<std::streamsize>::max()))
            {
                throw std::invalid_argument(
                    "Invalid encoder parameter name."
                );
            }

            write_value(
                file,
                static_cast<std::uint64_t>(parameter.name.size())
            );

            file.write(
                parameter.name.data(),
                static_cast<std::streamsize>(parameter.name.size())
            );

            if (!file)
            {
                throw std::runtime_error(
                    "Failed to write encoder parameter name."
                );
            }

            const auto& shape = parameter.value.shape();

            if (shape.empty() ||
                shape.size() >
                    static_cast<std::size_t>(
                        std::numeric_limits<std::uint32_t>::max()))
            {
                throw std::invalid_argument(
                    "Invalid encoder parameter shape."
                );
            }

            write_value(
                file,
                static_cast<std::uint32_t>(shape.size())
            );

            for (const std::size_t dimension : shape)
            {
                write_value(
                    file,
                    static_cast<std::uint64_t>(dimension)
                );
            }

            for (const float value : parameter.value.data())
            {
                write_value(file, value);
            }
        }

        file.flush();

        if (!file)
        {
            throw std::runtime_error(
                "Failed to write embedding model data."
            );
        }

        file.close();

        if (!file)
        {
            throw std::runtime_error(
                "Failed to close temporary embedding model file."
            );
        }

        replace_model_file(temporaryPath, filepath);
    }
    catch (...)
    {
        DeleteFileA(temporaryPath.c_str());
        throw;
    }
}

LoadedEmbeddingModel EmbeddingModelSerializer::load(
    const std::string& filepath) const
{
    std::ifstream file(filepath, std::ios::binary);

    if (!file)
    {
        throw std::runtime_error(
            "Could not open embedding model file for reading."
        );
    }

    char magic[sizeof(MODEL_MAGIC) - 1]{};

    file.read(magic, sizeof(magic));

    if (!file ||
        std::string(magic, sizeof(magic)) != MODEL_MAGIC)
    {
        throw std::runtime_error(
            "Invalid embedding model file format."
        );
    }

    const std::uint32_t version =
        read_value<std::uint32_t>(file);

    if (version != LEGACY_MODEL_VERSION &&
    version != MODEL_VERSION)
    {
        throw std::runtime_error(
            "Unsupported embedding model version."
        );
    }

    const std::uint64_t vocabularyLength =
        read_value<std::uint64_t>(file);

    if (vocabularyLength >
        static_cast<std::uint64_t>(
            std::numeric_limits<std::size_t>::max()) ||
        vocabularyLength >
        static_cast<std::uint64_t>(
            std::numeric_limits<std::streamsize>::max()))
    {
        throw std::runtime_error(
            "Invalid vocabulary data length."
        );
    }

    std::string vocabularyData(
        static_cast<std::size_t>(vocabularyLength),
        '\0'
    );

    file.read(
        vocabularyData.data(),
        static_cast<std::streamsize>(vocabularyLength)
    );

    if (!file)
    {
        throw std::runtime_error(
            "Incomplete vocabulary data in embedding model."
        );
    }

    std::stringstream vocabularyStream(
        vocabularyData,
        std::ios::in | std::ios::binary
    );

    Vocabulary vocabulary;
    vocabulary.load(vocabularyStream);

    if (!vocabulary.isFrozen())
    {
        throw std::runtime_error(
            "Embedding model contains an unfrozen vocabulary."
        );
    }

    const std::size_t vocabularySize = checked_size(
        read_value<std::uint64_t>(file),
        "Invalid embedding vocabulary size."
    );

    const std::size_t embeddingDim = checked_size(
        read_value<std::uint64_t>(file),
        "Invalid embedding dimension."
    );

    if (vocabularySize != vocabulary.size())
    {
        throw std::runtime_error(
            "Stored vocabulary and embedding sizes do not match."
        );
    }

    if (vocabularySize >
        std::numeric_limits<std::size_t>::max() / embeddingDim)
    {
        throw std::runtime_error(
            "Embedding dimensions overflow."
        );
    }

    const std::int32_t storedPaddingIndex =
        read_value<std::int32_t>(file);

    std::optional<int> paddingIndex;

    if (storedPaddingIndex == -1)
    {
        paddingIndex = std::nullopt;
    }
    else if (storedPaddingIndex >= 0 &&
             static_cast<std::uint64_t>(storedPaddingIndex) <
                 vocabularySize)
    {
        paddingIndex = static_cast<int>(storedPaddingIndex);
    }
    else
    {
        throw std::runtime_error(
            "Invalid embedding padding index."
        );
    }

    if (paddingIndex.has_value() && *paddingIndex != 0)
    {
        throw std::runtime_error(
            "Embedding padding index does not match vocabulary padding token."
        );
    }
    const std::size_t weightCount =
    vocabularySize * embeddingDim;

if (weightCount >
    static_cast<std::size_t>(
        std::numeric_limits<std::streamsize>::max()
    ) / sizeof(float))
{
    throw std::runtime_error(
        "Embedding weights are too large."
    );
}

    std::vector<float> weightData(weightCount);

    for (float& weight : weightData)
    {
        weight = read_value<float>(file);
    }

        if (paddingIndex.has_value())
    {
        const std::size_t paddingOffset =
            static_cast<std::size_t>(*paddingIndex) * embeddingDim;

        for (std::size_t i = 0; i < embeddingDim; ++i)
        {
            if (weightData[paddingOffset + i] != 0.0f)
            {
                throw std::runtime_error(
                    "Stored embedding padding row must contain only zeros."
                );
            }
        }
    }

    TextEncoderType encoderType = TextEncoderType::MeanPooling;
    std::size_t encoderHiddenSize = 0;
    std::vector<ParameterUpdate> encoderParameters;

    if (version == MODEL_VERSION)
    {
        const std::uint32_t storedEncoderType =
            read_value<std::uint32_t>(file);

        if (storedEncoderType !=
                static_cast<std::uint32_t>(TextEncoderType::MeanPooling) &&
            storedEncoderType !=
                static_cast<std::uint32_t>(TextEncoderType::GRU))
        {
            throw std::runtime_error(
                "Unsupported text encoder type."
            );
        }

        encoderType = static_cast<TextEncoderType>(storedEncoderType);

        const std::uint64_t storedHiddenSize =
            read_value<std::uint64_t>(file);

        const std::uint32_t parameterCount =
            read_value<std::uint32_t>(file);

        if (encoderType == TextEncoderType::MeanPooling)
        {
            if (storedHiddenSize != 0 || parameterCount != 0)
            {
                throw std::runtime_error(
                    "Invalid MeanPooling encoder metadata."
                );
            }
        }
        else
        {
            encoderHiddenSize = checked_size(
                storedHiddenSize,
                "Invalid GRU hidden size."
            );

            if (encoderHiddenSize != embeddingDim ||
                parameterCount != 9)
            {
                throw std::runtime_error(
                    "Invalid GRU encoder metadata."
                );
            }
        }

        for (std::uint32_t i = 0; i < parameterCount; ++i)
        {
            const std::uint64_t nameLength =
                read_value<std::uint64_t>(file);

            if (nameLength == 0 ||
                nameLength >
                    static_cast<std::uint64_t>(
                        std::numeric_limits<std::size_t>::max()) ||
                nameLength >
                    static_cast<std::uint64_t>(
                        std::numeric_limits<std::streamsize>::max()))
            {
                throw std::runtime_error(
                    "Invalid encoder parameter name length."
                );
            }

            std::string name(
                static_cast<std::size_t>(nameLength),
                '\0'
            );

            file.read(
                name.data(),
                static_cast<std::streamsize>(nameLength)
            );

            if (!file)
            {
                throw std::runtime_error(
                    "Incomplete encoder parameter name."
                );
            }

            const std::uint32_t rank =
                read_value<std::uint32_t>(file);

            if (rank == 0 || rank > 2)
            {
                throw std::runtime_error(
                    "Invalid encoder parameter rank."
                );
            }

            std::vector<std::size_t> shape;
            shape.reserve(rank);

            std::size_t elementCount = 1;

            for (std::uint32_t dimensionIndex = 0;
                 dimensionIndex < rank;
                 ++dimensionIndex)
            {
                const std::size_t dimension = checked_size(
                    read_value<std::uint64_t>(file),
                    "Invalid encoder parameter dimension."
                );

                if (elementCount >
                    std::numeric_limits<std::size_t>::max() / dimension)
                {
                    throw std::runtime_error(
                        "Encoder parameter dimensions overflow."
                    );
                }

                elementCount *= dimension;
                shape.push_back(dimension);
            }

            if (elementCount >
                static_cast<std::size_t>(
                    std::numeric_limits<std::streamsize>::max()
                ) / sizeof(float))
            {
                throw std::runtime_error(
                    "Encoder parameter is too large."
                );
            }

            std::vector<float> values(elementCount);

            for (float& value : values)
            {
                value = read_value<float>(file);
            }

            encoderParameters.emplace_back(
                ParameterUpdate{
                    std::move(name),
                    Tensor(std::move(values), std::move(shape))
                }
            );
        }
    }

    if (file.peek() != std::char_traits<char>::eof())
    {
        throw std::runtime_error(
            "Unexpected trailing data in embedding model."
        );
    }

    Embedding embedding(
        vocabularySize,
        embeddingDim,
        42,
        paddingIndex
    );

    Tensor loadedWeights(
        std::move(weightData),
        {vocabularySize, embeddingDim}
    );

    embedding.apply_parameter_update(
        std::move(loadedWeights)
    );

        LoadedEmbeddingModel loadedModel(
        std::move(vocabulary),
        std::move(embedding)
    );

    loadedModel.encoder_type = encoderType;
    loadedModel.encoder_hidden_size = encoderHiddenSize;
    loadedModel.encoder_parameters = std::move(encoderParameters);

    return loadedModel;
}
