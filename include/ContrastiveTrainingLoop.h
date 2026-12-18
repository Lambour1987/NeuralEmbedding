//18-12-2026


#pragma once

#include "ContrastiveDataset.h"
#include "TextContrastiveTrainer.h"

#include <cstddef>
#include <vector>

class ContrastiveTrainingLoop
{
public:
    explicit ContrastiveTrainingLoop(
        TextContrastiveTrainer& trainer
    );

    std::vector<float> train(
        const ContrastiveDataset& dataset,
        std::size_t epochs,
        std::size_t batch_size,
        float margin = 1.0f
    );

private:
    TextContrastiveTrainer& trainer_;
};
