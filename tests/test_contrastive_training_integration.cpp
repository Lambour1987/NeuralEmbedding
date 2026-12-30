#include "ContrastiveDatasetLoader.h"
#include "TextContrastiveTrainer.h"
#include "TrainableGradientDescent.h"
#include "ContrastiveTrainingLoop.h"
#include "EmbeddingModelSerializer.h"
#include "MeanPooling.h"
#include "TensorOps.h"


#include <cassert>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

Tensor create_sentence_embedding(
    const std::string& text,
    const TextTokenizer& tokenizer,
    const Vocabulary& vocabulary,
    Embedding& embedding,
    MeanPooling& pooling)
{
    const std::vector<std::string> tokens = tokenizer.tokenize(text);
    const std::vector<int> token_ids = vocabulary.encode(tokens);

    const Tensor token_embeddings = embedding.forward(token_ids);

    return pooling.forward(token_embeddings, token_ids, 0);
}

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

    const std::vector<float> weights_before =
    embedding.weights().data();
    
    // 4. Train the model over multiple epochs.
    ContrastiveTrainingLoop training_loop(trainer);

    const std::vector<float> epoch_losses =
        training_loop.train(dataset, 100, 3);

    assert(epoch_losses.size() == 100);

    for (const float epoch_loss : epoch_losses)
    {
        assert(std::isfinite(epoch_loss));
        assert(epoch_loss >= 0.0f);
    }

    // 5. Verify that training updates the embedding weights.
    const std::vector<float> weights_after =
        embedding.weights().data();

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

    // 6. Verify that training separates similar and unrelated texts.
    const Tensor cat_embedding = create_sentence_embedding(
        "The cat sits.", tokenizer, vocabulary, embedding, pooling);

    const Tensor similar_embedding = create_sentence_embedding(
        "A cat sits.", tokenizer, vocabulary, embedding, pooling);

    const Tensor unrelated_embedding = create_sentence_embedding(
        "The dog runs.", tokenizer, vocabulary, embedding, pooling);

    const float similar_similarity =
        cosine_similarity(cat_embedding, similar_embedding);

    const float unrelated_similarity =
        cosine_similarity(cat_embedding, unrelated_embedding);

    assert(std::isfinite(similar_similarity));
    assert(std::isfinite(unrelated_similarity));
    assert(similar_similarity > unrelated_similarity);

    // 7. Store similarity scores before saving the trained model.
    const float similar_similarity_before_save =
    similar_similarity;

    const float unrelated_similarity_before_save =
    unrelated_similarity;

    // 8. Save and reload the trained model.
    const std::string filepath =
        "test_contrastive_training_model.tmp";

    EmbeddingModelSerializer serializer;

    serializer.save(
        embedding,
        vocabulary,
        filepath
    );

    LoadedEmbeddingModel loaded =
        serializer.load(filepath);

    // 9. Verify semantic similarity after model reload.
const Tensor loaded_cat_embedding =
    create_sentence_embedding(
        "The cat sits.",
        tokenizer,
        loaded.vocabulary,
        loaded.embedding,
        pooling
    );

const Tensor loaded_similar_embedding =
    create_sentence_embedding(
        "A cat sits.",
        tokenizer,
        loaded.vocabulary,
        loaded.embedding,
        pooling
    );

const Tensor loaded_unrelated_embedding =
    create_sentence_embedding(
        "The dog runs.",
        tokenizer,
        loaded.vocabulary,
        loaded.embedding,
        pooling
    );

    const float similar_similarity_after_load =
        cosine_similarity(
            loaded_cat_embedding,
            loaded_similar_embedding
        );

    const float unrelated_similarity_after_load =
        cosine_similarity(
            loaded_cat_embedding,
            loaded_unrelated_embedding
        );

    assert(
        std::abs(
            similar_similarity_before_save -
            similar_similarity_after_load
        ) < 1e-6f
    );

    assert(
        std::abs(
            unrelated_similarity_before_save -
            unrelated_similarity_after_load
        ) < 1e-6f
    );

    assert(
        similar_similarity_after_load >
        unrelated_similarity_after_load
    );

    std::remove(filepath.c_str());    

    return 0;
}
