//11-12-2026: Deels hergebruikt van tokenizer SearchEngine


#include "TextTokenizer.h"

#include <utf8proc.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>

std::vector<std::string> TextTokenizer::tokenize(
    const std::string& text
) const
{
    std::vector<std::string> tokens;

    if (text.empty())
    {
        return tokens;
    }

    // Validate UTF-8 and normalize Unicode to NFC.
    utf8proc_uint8_t* normalized = nullptr;

    const auto options = static_cast<utf8proc_option_t>(
        UTF8PROC_STABLE |
        UTF8PROC_COMPOSE
    );

    const auto length = utf8proc_map(
        reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
        static_cast<utf8proc_ssize_t>(text.size()),
        &normalized,
        options
    );

        std::unique_ptr<
            utf8proc_uint8_t,
            decltype(&std::free)
        > normalizedOwner(normalized, &std::free);

    if (length < 0)
    {
        throw std::invalid_argument(
            "TextTokenizer: invalid UTF-8 input."
        );
    }

        std::string normalizedText(
            reinterpret_cast<const char*>(normalizedOwner.get()),
            static_cast<std::size_t>(length)
    );

    // Convert Unicode text to lowercase.
    utf8proc_uint8_t* lowercase = nullptr;

    const auto lowercaseLength = utf8proc_map(
        reinterpret_cast<const utf8proc_uint8_t*>(
            normalizedText.data()
        ),
        static_cast<utf8proc_ssize_t>(normalizedText.size()),
        &lowercase,
        static_cast<utf8proc_option_t>(
            UTF8PROC_STABLE |
            UTF8PROC_COMPOSE |
            UTF8PROC_CASEFOLD
        )
    );

    std::unique_ptr<
        utf8proc_uint8_t,
        decltype(&std::free)
    > lowercaseOwner(lowercase, &std::free);

    if (lowercaseLength < 0)
    {
        throw std::runtime_error(
            "TextTokenizer: Unicode case folding failed."
        );
    }

    std::string processedText(
        reinterpret_cast<const char*>(lowercaseOwner.get()),
        static_cast<std::size_t>(lowercaseLength)
    );

    // Split text into words and punctuation tokens.
    std::string currentToken;

    const auto* cursor =
        reinterpret_cast<const utf8proc_uint8_t*>(
            processedText.data()
        );

    const auto* end = cursor + processedText.size();

    while (cursor < end)
    {
        utf8proc_int32_t codepoint = 0;

        const auto decodedLength = utf8proc_iterate(
            cursor,
            static_cast<utf8proc_ssize_t>(end - cursor),
            &codepoint
        );

        if (decodedLength < 0)
        {
            throw std::runtime_error(
                "TextTokenizer: Unicode decoding failed."
            );
        }

        const auto category = utf8proc_category(codepoint);

        const bool isLetter =
            category >= UTF8PROC_CATEGORY_LU &&
            category <= UTF8PROC_CATEGORY_LO;

        const bool isNumber =
            category >= UTF8PROC_CATEGORY_ND &&
            category <= UTF8PROC_CATEGORY_NO;

        const bool isMark =
            category == UTF8PROC_CATEGORY_MN ||
            category == UTF8PROC_CATEGORY_MC ||
            category == UTF8PROC_CATEGORY_ME;

        if (isLetter || isNumber || isMark)
        {
            currentToken.append(
                reinterpret_cast<const char*>(cursor),
                static_cast<std::size_t>(decodedLength)
            );
        }
        else
        {
            if (!currentToken.empty())
            {
                tokens.push_back(currentToken);
                currentToken.clear();
            }

            // Ignore whitespace, but preserve punctuation.
            if (category != UTF8PROC_CATEGORY_ZS &&
                category != UTF8PROC_CATEGORY_ZL &&
                category != UTF8PROC_CATEGORY_ZP &&
                codepoint != '\t' &&
                codepoint != '\n' &&
                codepoint != '\r' &&
                codepoint != '\f' &&
                codepoint != '\v')
            {
                tokens.emplace_back(
                    reinterpret_cast<const char*>(cursor),
                    static_cast<std::size_t>(decodedLength)
                );
            }
        }

        cursor += decodedLength;
    }

    if (!currentToken.empty())
    {
        tokens.push_back(currentToken);
    }

    return tokens;
}
