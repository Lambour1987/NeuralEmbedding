//18-12-2026


#include "ContrastiveTrainingLoop.h"

#include <stdexcept>

ContrastiveTrainingLoop::ContrastiveTrainingLoop(
    TextContrastiveTrainer& trainer
)
    : trainer_(trainer)
{
}

std::vector<float> ContrastiveTrainingLoop::train(
    const ContrastiveDataset& dataset,
    std::size_t epochs,
    std::size_t batch_size,
    float margin
)
{
    if (dataset.empty())
    {
        throw std::invalid_argument(
            "Contrastive training dataset cannot be empty."
        );
    }

    if (epochs == 0)
    {
        throw std::invalid_argument(
            "Number of epochs must be greater than zero."
        );
    }

    if (batch_size == 0)
    {
        throw std::invalid_argument(
            "Batch size must be greater than zero."
        );
    }

    std::vector<float> epoch_losses;
    epoch_losses.reserve(epochs);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch)
    {
        float total_loss = 0.0f;

        for (std::size_t start = 0; start < dataset.size();)
        {
            const std::vector<ContrastiveExample> batch =
                dataset.get_batch(start, batch_size);

            const float batch_loss =
                trainer_.train_batch(batch, margin);

            total_loss +=
                batch_loss * static_cast<float>(batch.size());

            start += batch.size();
        }

        const float average_loss =
            total_loss / static_cast<float>(dataset.size());

        epoch_losses.push_back(average_loss);
    }

    return epoch_losses;
}
