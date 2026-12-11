//11-12-2026: Deels hergebruikt van tokenizer SearchEngine


#pragma once

#include <string>
#include <vector>

class TextTokenizer
{
public:
    std::vector<std::string> tokenize(
        const std::string& text
    ) const;
};
