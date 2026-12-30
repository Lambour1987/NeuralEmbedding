//18-12-2026


#include "ContrastiveTrainingLoop.h"
#include "TrainableGradientDescent.h"
#include "MeanPooling.h"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

int main()
{
    // 1. Prepare a small dataset.
    ContrastiveDataset dataset;

    dataset.add({"The cat sits.", "A cat sits.", true});
    dataset.add({"The dog runs.", "A dog runs.", true});
    dataset.add({"The cat sits.", "The dog runs.", false});

    // 2. Prepare and freeze the vocabulary.
    TextTokenizer tokenizer;
    Vocabulary vocabulary;

    for (const ContrastiveExample& example :
         dataset.get_batch(0, dataset.size()))
    {
        for (const std::string& token :
             tokenizer.tokenize(example.first_text))
        {
            vocabulary.addToken(token);
        }

        for (const std::string& token :
             tokenizer.tokenize(example.second_text))
        {
            vocabulary.addToken(token);
        }
    }

    vocabulary.freeze();

    // 3. Create two identical training setups.
    Embedding loop_embedding(vocabulary.size(), 8, 42, 0);
    Embedding manual_embedding(vocabulary.size(), 8, 42, 0);

    MeanPooling loop_pooling;
    MeanPooling manual_pooling;

    TrainableGradientDescent loop_optimizer(0.01f);
    TrainableGradientDescent manual_optimizer(0.01f);

    TextContrastiveTrainer loop_trainer(
        tokenizer,
        vocabulary,
        loop_embedding,
        loop_pooling,
        loop_optimizer
    );

    TextContrastiveTrainer manual_trainer(
        tokenizer,
        vocabulary,
        manual_embedding,
        manual_pooling,
        manual_optimizer
    );

    // 4. Calculate expected losses manually.
    std::vector<float> expected_losses;

    constexpr std::size_t epochs = 2;
    constexpr std::size_t batch_size = 2;

    for (std::size_t epoch = 0; epoch < epochs; ++epoch)
    {
        float total_loss = 0.0f;

        for (std::size_t start = 0; start < dataset.size();)
        {
            const std::vector<ContrastiveExample> batch =
                dataset.get_batch(start, batch_size);

            const float batch_loss =
                manual_trainer.train_batch(batch);

            total_loss +=
                batch_loss * static_cast<float>(batch.size());

            start += batch.size();
        }

        expected_losses.push_back(
            total_loss / static_cast<float>(dataset.size())
        );
    }

    // 5. Train using the new training loop.
    ContrastiveTrainingLoop training_loop(loop_trainer);

    const std::vector<float> actual_losses =
        training_loop.train(dataset, epochs, batch_size);

    assert(actual_losses.size() == epochs);

    for (std::size_t i = 0; i < epochs; ++i)
    {
        assert(std::isfinite(actual_losses[i]));
        assert(std::abs(actual_losses[i] - expected_losses[i]) < 1e-6f);
    }

    // 6. Verify invalid input is rejected.
    ContrastiveDataset empty_dataset;

    bool empty_rejected = false;

    try
    {
        training_loop.train(empty_dataset, 1, 2);
    }
    catch (const std::invalid_argument&)
    {
        empty_rejected = true;
    }

    assert(empty_rejected);

    bool zero_epochs_rejected = false;

    try
    {
        training_loop.train(dataset, 0, 2);
    }
    catch (const std::invalid_argument&)
    {
        zero_epochs_rejected = true;
    }

    assert(zero_epochs_rejected);

    bool zero_batch_size_rejected = false;

    try
    {
        training_loop.train(dataset, 1, 0);
    }
    catch (const std::invalid_argument&)
    {
        zero_batch_size_rejected = true;
    }

    assert(zero_batch_size_rejected);

    return 0;
}
