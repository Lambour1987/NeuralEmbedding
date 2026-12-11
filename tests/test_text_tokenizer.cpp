//11-12-2026


#include "../include/TextTokenizer.h"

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

void check_tokens(
    const std::vector<std::string>& actual,
    const std::vector<std::string>& expected,
    const char* message
)
{
    check(actual == expected, message);
}

int main()
{
    TextTokenizer tokenizer;

    // Empty input
    check_tokens(
        tokenizer.tokenize(""),
        {},
        "Empty input should produce no tokens"
    );

    // Basic ASCII and case folding
    check_tokens(
        tokenizer.tokenize("Hello, WORLD!"),
        {"hello", ",", "world", "!"},
        "ASCII tokenization or case folding failed"
    );

    // Unicode letters and accents
    check_tokens(
        tokenizer.tokenize("caf\xC3\xA9"),
        {"caf\xC3\xA9"},
        "Unicode letters were not tokenized correctly"
    );

    // Unicode case folding: Straße -> strasse
    check_tokens(
        tokenizer.tokenize("Stra\xC3\x9F" "e"),
        {"strasse"},
        "Unicode case folding failed"
    );

    // Combining character: e + combining acute accent
    // should normalize to the composed character é.
    check_tokens(
        tokenizer.tokenize("e\xCC\x81"),
        {"\xC3\xA9"},
        "Unicode NFC normalization failed"
    );

    // Punctuation is preserved as separate tokens
    check_tokens(
        tokenizer.tokenize("don't..."),
        {"don", "'", "t", ".", ".", "."},
        "Punctuation tokenization failed"
    );

    // Numbers
    check_tokens(
        tokenizer.tokenize("model 123"),
        {"model", "123"},
        "Number tokenization failed"
    );

    // Invalid UTF-8 must throw
    bool exceptionThrown = false;

    try
    {
        tokenizer.tokenize(std::string(1, static_cast<char>(0xFF)));
    }
    catch (const std::invalid_argument&)
    {
        exceptionThrown = true;
    }

    check(
        exceptionThrown,
        "Invalid UTF-8 should throw std::invalid_argument"
    );

    std::cout << "All TextTokenizer tests passed!\n";

    return 0;
}
