//17-12-26


#pragma once

#include "TextContrastiveTrainer.h"

#include <cstddef>
#include <vector>

class ContrastiveDataset
{
public:
    void add(const ContrastiveExample& example);

    std::size_t size() const;

    bool empty() const;

    std::vector<ContrastiveExample> get_batch(
        std::size_t start,
        std::size_t batch_size
    ) const;

private:
    std::vector<ContrastiveExample> examples_;
};
