//11-12-2026


#include "Vocabulary.h"

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sstream>
#include <fstream>

void check(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

int main()
{
    Vocabulary vocabulary;

    // Special tokens
    check(vocabulary.size() == 4,
          "Vocabulary should contain four special tokens.");

    check(vocabulary.getId("<PAD>") == 0, "PAD ID incorrect.");
    check(vocabulary.getId("<UNK>") == 1, "UNK ID incorrect.");
    check(vocabulary.getId("<BOS>") == 2, "BOS ID incorrect.");
    check(vocabulary.getId("<EOS>") == 3, "EOS ID incorrect.");

    // Add tokens
    const int catId = vocabulary.addToken("cat");
    const int dogId = vocabulary.addToken("dog");

    check(catId == 4, "First regular token ID incorrect.");
    check(dogId == 5, "Second regular token ID incorrect.");

    // Duplicate token
    check(vocabulary.addToken("cat") == catId,
          "Duplicate token should retain its ID.");

    check(vocabulary.size() == 6,
          "Duplicate token should not increase vocabulary size.");

    // Unknown token
    check(vocabulary.getId("unknown") == 1,
          "Unknown token should return UNK ID.");

    // Reverse lookup
    check(vocabulary.getToken(catId) == "cat",
          "Reverse token lookup failed.");

    // Encode and decode
    const std::vector<std::string> tokens = {
        "cat", "dog", "unknown"
    };

    const std::vector<int> expectedIds = {
        4, 5, 1
    };

    check(vocabulary.encode(tokens) == expectedIds,
          "Token encoding failed.");

    check(vocabulary.decode(expectedIds) ==
          std::vector<std::string>({"cat", "dog", "<UNK>"}),
          "Token decoding failed.");

    // Freeze
    vocabulary.freeze();

    check(vocabulary.isFrozen(),
          "Vocabulary should be frozen.");

    check(vocabulary.addToken("bird") == 1,
          "Frozen vocabulary should return UNK for new tokens.");

    check(vocabulary.size() == 6,
          "Frozen vocabulary should not grow.");

    // Invalid token ID
    bool invalidIdThrown = false;

    try
    {
        vocabulary.getToken(-1);
    }
    catch (const std::out_of_range&)
    {
        invalidIdThrown = true;
    }

    check(invalidIdThrown,
          "Invalid token ID should throw.");

    // Empty token
    bool emptyTokenThrown = false;

    try
    {
        vocabulary.addToken("");
    }
    catch (const std::invalid_argument&)
    {
        emptyTokenThrown = true;
    }

    check(emptyTokenThrown,
          "Empty token should throw.");

    // Save and load
    const std::string filepath = "test_vocabulary.tmp";

    vocabulary.save(filepath);

    Vocabulary loadedVocabulary;
    loadedVocabulary.load(filepath);

    check(loadedVocabulary.size() == vocabulary.size(),
          "Loaded vocabulary size incorrect.");

    check(loadedVocabulary.getId("cat") == catId,
          "Loaded token ID incorrect.");

    check(loadedVocabulary.getToken(dogId) == "dog",
          "Loaded reverse lookup failed.");

    check(loadedVocabulary.isFrozen(),
          "Loaded frozen state incorrect.");

      // Stream save and load
    std::stringstream stream;

    vocabulary.save(stream);

    Vocabulary streamLoadedVocabulary;
    streamLoadedVocabulary.load(stream);

    check(streamLoadedVocabulary.size() == vocabulary.size(),
          "Stream-loaded vocabulary size incorrect.");

    check(streamLoadedVocabulary.getId("cat") == catId,
          "Stream-loaded token ID incorrect.");

    check(streamLoadedVocabulary.getToken(dogId) == "dog",
          "Stream-loaded reverse lookup failed.");

    check(streamLoadedVocabulary.isFrozen(),
          "Stream-loaded frozen state incorrect.");
    std::remove(filepath.c_str());

      // Corrupted vocabulary file: incomplete token data
    const std::string corruptedFilepath = "test_vocabulary_corrupted.tmp";

      {
      std::ofstream corruptedFile(
            corruptedFilepath,
            std::ios::binary
      );

          corruptedFile
            << "NEURAL_VOCABULARY_1\n"
            << "1\n"
            << "5\n"
            << "5\n"
            << "<PAD>\n"
            << "5\n"
            << "<UNK>\n"
            << "5\n"
            << "<BOS>\n"
            << "5\n"
            << "<EOS>\n"
            << "10\n"
            << "cat";
      }

      Vocabulary protectedVocabulary;
      protectedVocabulary.addToken("original");

      bool corruptedFileRejected = false;

      try
      {
            protectedVocabulary.load(corruptedFilepath);
      }
            catch (const std::runtime_error&)
      {
            corruptedFileRejected = true;
      }

      check(
      corruptedFileRejected,
      "Incomplete vocabulary data should be rejected."
      );

      check(
      protectedVocabulary.getId("original") == 4,
      "Failed loading should preserve the existing vocabulary."
      );

      check(
      protectedVocabulary.size() == 5,
      "Failed loading should not change vocabulary size."
      );

      std::remove(corruptedFilepath.c_str());

      std::cout << "All Vocabulary tests passed!\n";

    return 0;
}
