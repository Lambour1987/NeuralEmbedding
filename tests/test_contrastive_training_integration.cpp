//17-12-2026


#include "ContrastiveDatasetLoader.h"
#include "TextContrastiveTrainer.h"
#include "TrainableGradientDescent.h"

#include <cassert>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

int main()
{
    // 1. Load a small contrastive dataset from CSV.
    std::istringstream csv(
        "first_text,second_text,similar\n"
        "\"The cat sits.\",\"A cat sits.\",true\n"
        "\"The dog runs.\",\"A dog runs.\",true\n"
        "\"The cat sits.\",\"The dog runs.\",false\n"
    );

    ContrastiveDatasetLoader loader;
    const ContrastiveDataset dataset = loader.load(csv);

    assert(dataset.size() == 3);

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

    // 3. Initialize the model and trainer.
    Embedding embedding(vocabulary.size(), 8, 42, 0);
    MeanPooling pooling;
    TrainableGradientDescent optimizer(0.01f);

    TextContrastiveTrainer trainer(
        tokenizer,
        vocabulary,
        embedding,
        pooling,
        optimizer
    );

    // 4. Retrieve the complete dataset as a training batch.
    const std::vector<ContrastiveExample> batch =
        dataset.get_batch(0, dataset.size());

    assert(batch.size() == 3);

    // 5. Verify that training updates the embedding weights.
    const std::vector<float> weights_before =
        embedding.weights().data();

    const float loss = trainer.train_batch(batch);

    const std::vector<float> weights_after =
        embedding.weights().data();

    assert(std::isfinite(loss));
    assert(loss >= 0.0f);
    assert(weights_before.size() == weights_after.size());

    bool weights_changed = false;

    for (std::size_t i = 0; i < weights_before.size(); ++i)
    {
        if (std::abs(weights_before[i] - weights_after[i]) > 1e-7f)
        {
            weights_changed = true;
            break;
        }
    }

    assert(weights_changed);

    return 0;
}
