//17-12-26

#pragma once

#include "ContrastiveDataset.h"

#include <iosfwd>
#include <string>

class ContrastiveDatasetLoader
{
public:
    ContrastiveDataset load(
        const std::string& filename
    ) const;

    ContrastiveDataset load(
        std::istream& stream
    ) const;
};
