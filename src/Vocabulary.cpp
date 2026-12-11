//11-12-26

#include "Vocabulary.h"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

Vocabulary::Vocabulary()
    : frozen_(false),
      unknownTokenId_(-1)
{
    initializeSpecialTokens();
}

void Vocabulary::initializeSpecialTokens()
{
    addToken("<PAD>");
    unknownTokenId_ = addToken("<UNK>");
    addToken("<BOS>");
    addToken("<EOS>");
}

int Vocabulary::addToken(const std::string& token)
{
    if (token.empty())
    {
        throw std::invalid_argument("Token cannot be empty.");
    }

    const auto existing = tokenToId_.find(token);

    if (existing != tokenToId_.end())
    {
        return existing->second;
    }

    if (frozen_)
    {
        return unknownTokenId_;
    }

    if (idToToken_.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::overflow_error("Vocabulary exceeds maximum token ID.");
    }

    const int id = static_cast<int>(idToToken_.size());

    tokenToId_.emplace(token, id);
    idToToken_.push_back(token);

    return id;
}

int Vocabulary::getId(const std::string& token) const
{
    const auto it = tokenToId_.find(token);

    if (it == tokenToId_.end())
    {
        return unknownTokenId_;
    }

    return it->second;
}

std::string Vocabulary::getToken(int id) const
{
    if (id < 0 ||
        static_cast<std::size_t>(id) >= idToToken_.size())
    {
        throw std::out_of_range("Invalid vocabulary token ID.");
    }

    return idToToken_[static_cast<std::size_t>(id)];
}

std::vector<int> Vocabulary::encode(
    const std::vector<std::string>& tokens
) const
{
    std::vector<int> ids;
    ids.reserve(tokens.size());

    for (const std::string& token : tokens)
    {
        ids.push_back(getId(token));
    }

    return ids;
}

std::vector<std::string> Vocabulary::decode(
    const std::vector<int>& ids
) const
{
    std::vector<std::string> tokens;
    tokens.reserve(ids.size());

    for (const int id : ids)
    {
        tokens.push_back(getToken(id));
    }

    return tokens;
}

void Vocabulary::freeze()
{
    frozen_ = true;
}

bool Vocabulary::isFrozen() const
{
    return frozen_;
}

std::size_t Vocabulary::size() const
{
    return idToToken_.size();
}

void Vocabulary::save(const std::string& filepath) const
{
    std::ofstream file(filepath, std::ios::binary);

    if (!file)
    {
        throw std::runtime_error("Could not open vocabulary file for writing.");
    }

    file << "NEURAL_VOCABULARY_1\n";
    file << (frozen_ ? 1 : 0) << '\n';
    file << idToToken_.size() << '\n';

    for (const std::string& token : idToToken_)
    {
        file << token.size() << '\n';
        file.write(token.data(),
                   static_cast<std::streamsize>(token.size()));
        file.put('\n');
    }

    if (!file)
    {
        throw std::runtime_error("Failed to write vocabulary file.");
    }
}

void Vocabulary::load(const std::string& filepath)
{
    std::ifstream file(filepath, std::ios::binary);

    if (!file)
    {
        throw std::runtime_error("Could not open vocabulary file for reading.");
    }

    std::string magic;
    std::getline(file, magic);

    if (magic != "NEURAL_VOCABULARY_1")
    {
        throw std::runtime_error("Invalid vocabulary file format.");
    }

    int frozenValue = -1;

    if (!(file >> frozenValue) ||
        (frozenValue != 0 && frozenValue != 1))
    {
        throw std::runtime_error("Invalid vocabulary frozen state.");
    }

    std::size_t tokenCount = 0;

    if (!(file >> tokenCount) || tokenCount < 4)
    {
        throw std::runtime_error("Invalid vocabulary token count.");
    }

    if (tokenCount >
        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1ULL)
    {
        throw std::runtime_error("Vocabulary contains too many tokens.");
    }

    file.get();

    std::vector<std::string> loadedTokens;
    loadedTokens.reserve(tokenCount);

    std::unordered_map<std::string, int> loadedTokenToId;
    loadedTokenToId.reserve(tokenCount);

    for (std::size_t i = 0; i < tokenCount; ++i)
    {
        std::size_t tokenLength = 0;

        if (!(file >> tokenLength))
        {
            throw std::runtime_error("Invalid token length in vocabulary file.");
        }

        file.get();

        std::string token(tokenLength, '\0');

        file.read(token.data(),
                  static_cast<std::streamsize>(tokenLength));

        if (!file || file.get() != '\n')
        {
            throw std::runtime_error("Incomplete token in vocabulary file.");
        }

        if (token.empty() ||
            !loadedTokenToId.emplace(token, static_cast<int>(i)).second)
        {
            throw std::runtime_error("Empty or duplicate token in vocabulary.");
        }

        loadedTokens.push_back(std::move(token));
    }

    const auto checkSpecialToken =
        [&loadedTokens](std::size_t id, const std::string& expected)
        {
            return loadedTokens[id] == expected;
        };

    if (!checkSpecialToken(0, "<PAD>") ||
        !checkSpecialToken(1, "<UNK>") ||
        !checkSpecialToken(2, "<BOS>") ||
        !checkSpecialToken(3, "<EOS>"))
    {
        throw std::runtime_error("Vocabulary special tokens are invalid.");
    }

    std::string trailingData;

    if (file.get() != EOF)
    {
        throw std::runtime_error("Unexpected trailing data in vocabulary file.");
    }

    // Only replace the current vocabulary after complete validation.
    idToToken_ = std::move(loadedTokens);
    tokenToId_ = std::move(loadedTokenToId);
    frozen_ = (frozenValue == 1);
    unknownTokenId_ = 1;
}
