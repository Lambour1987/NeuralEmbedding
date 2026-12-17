//17-12-26

#include "ContrastiveDataset.h"

#include <algorithm>

void ContrastiveDataset::add(const ContrastiveExample& example)
{
    examples_.push_back(example);
}

std::size_t ContrastiveDataset::size() const
{
    return examples_.size();
}

bool ContrastiveDataset::empty() const
{
    return examples_.empty();
}

std::vector<ContrastiveExample> ContrastiveDataset::get_batch(
    std::size_t start,
    std::size_t batch_size
) const
{
    std::vector<ContrastiveExample> batch;

    if (start >= examples_.size() || batch_size == 0)
    {
        return batch;
    }

    const std::size_t remaining = examples_.size() - start;
    const std::size_t count = std::min(batch_size, remaining);
    const std::size_t end = start + count;

    for (std::size_t i = start; i < end; ++i)
    {
        batch.push_back(examples_[i]);
    }

    return batch;
}