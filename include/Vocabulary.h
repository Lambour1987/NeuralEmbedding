//11-12-2026


#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>
#include <iosfwd>

class Vocabulary
{
public:
    Vocabulary();

    // Add a token or return its existing ID.
    int addToken(const std::string& token);

    // Retrieve the ID of a token.
    // Unknown tokens return the ID of <UNK>.
    int getId(const std::string& token) const;

    // Retrieve a token using its ID.
    std::string getToken(int id) const;

    // Convert tokens into token IDs.
    std::vector<int> encode(
        const std::vector<std::string>& tokens
    ) const;

    // Convert token IDs back into tokens.
    std::vector<std::string> decode(
        const std::vector<int>& ids
    ) const;

    // Prevent new tokens from being added.
    void freeze();

    bool isFrozen() const;

    // Return the number of tokens.
    std::size_t size() const;

    // Save and load the vocabulary.
    void save(const std::string& filepath) const;
    void load(const std::string& filepath);

    void save(std::ostream& stream) const;
    void load(std::istream& stream);

private:
    std::unordered_map<std::string, int> tokenToId_;
    std::vector<std::string> idToToken_;

    bool frozen_;

    int unknownTokenId_;

    void initializeSpecialTokens();
};
