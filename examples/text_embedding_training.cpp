//20-12-2026


#include "ContrastiveDatasetLoader.h"
#include "TextEmbeddingModel.h"
#include "TextContrastiveTrainer.h"
#include "TrainableGradientDescent.h"
#include "ContrastiveTrainingLoop.h"
#include "EmbeddingModelSerializer.h"
#include "TensorOps.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#include <algorithm>
#include <random>

int main(int argc, char* argv[])
{
    if (argc != 3)
    {
        std::cerr
            << "Usage: text_embedding_training <dataset.csv> <model.bin>\n";
        return 1;
    }

    try
    {
        const std::string dataset_path = argv[1];
        const std::string model_path = argv[2];

        // 1. Load the complete dataset.
        ContrastiveDatasetLoader loader;
        ContrastiveDataset dataset = loader.load(dataset_path);

        if (dataset.empty())
        {
            throw std::runtime_error("Dataset is empty.");
        }

        const std::vector<ContrastiveExample> examples =
            dataset.get_batch(0, dataset.size());

        // 2. Split positive and negative examples separately.
        std::vector<ContrastiveExample> positive_examples;
        std::vector<ContrastiveExample> negative_examples;

        for (const ContrastiveExample& example : examples)
        {
            if (example.similar)
            {
                positive_examples.push_back(example);
            }
            else
            {
                negative_examples.push_back(example);
            }
        }

        if (positive_examples.size() < 2 ||
            negative_examples.size() < 2)
        {
            throw std::runtime_error(
                "At least two positive and two negative examples are required."
            );
        }

        // 3. Shuffle reproducibly and split 75/25.
        std::mt19937 generator(42);

        std::shuffle(
            positive_examples.begin(),
            positive_examples.end(),
            generator
        );

        std::shuffle(
            negative_examples.begin(),
            negative_examples.end(),
            generator
        );

        const std::size_t positive_validation_count =
            positive_examples.size() / 4;

        const std::size_t negative_validation_count =
            negative_examples.size() / 4;

        ContrastiveDataset training_dataset;
        ContrastiveDataset validation_dataset;

        for (std::size_t i = 0; i < positive_examples.size(); ++i)
        {
            if (i < positive_validation_count)
            {
                validation_dataset.add(positive_examples[i]);
            }
            else
            {
                training_dataset.add(positive_examples[i]);
            }
        }

        for (std::size_t i = 0; i < negative_examples.size(); ++i)
        {
            if (i < negative_validation_count)
            {
                validation_dataset.add(negative_examples[i]);
            }
            else
            {
                training_dataset.add(negative_examples[i]);
            }
        }

        // 4. Build vocabulary using training data only.
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        const std::vector<ContrastiveExample> training_examples =
            training_dataset.get_batch(0, training_dataset.size());

        for (const ContrastiveExample& example : training_examples)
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

        // 5. Initialize embedding model and optimizer.
        constexpr std::size_t embedding_dimension = 8;
        constexpr std::size_t epochs = 100;
        constexpr std::size_t batch_size = 3;

        Embedding embedding(
            vocabulary.size(),
            embedding_dimension,
            42,
            0
        );

        MeanPooling pooling;
        TrainableGradientDescent optimizer(0.01f);

        TextContrastiveTrainer trainer(
            tokenizer,
            vocabulary,
            embedding,
            pooling,
            optimizer
        );

        // 6. Train using training data only.
        ContrastiveTrainingLoop training_loop(trainer);

        const std::vector<float> epoch_losses =
            training_loop.train(
                training_dataset,
                epochs,
                batch_size
            );

        std::cout << "Training completed.\n";
        std::cout << "Training examples: "
                  << training_dataset.size() << '\n';
        std::cout << "Validation examples: "
                  << validation_dataset.size() << '\n';
        std::cout << "Vocabulary size: "
                  << vocabulary.size() << '\n';
        std::cout << "Embedding dimension: "
                  << embedding_dimension << '\n';
        std::cout << "Final training loss: "
                  << epoch_losses.back() << '\n';

        // 7. Save and reload the trained model.
        EmbeddingModelSerializer serializer;
        serializer.save(embedding, vocabulary, model_path);

        std::cout << "Model saved to: " << model_path << '\n';

        LoadedEmbeddingModel loaded = serializer.load(model_path);
        TextEmbeddingModel model(std::move(loaded));

        // 8. Evaluate using validation data only.
        float positive_similarity_sum = 0.0f;
        float negative_similarity_sum = 0.0f;

        std::size_t positive_count = 0;
        std::size_t negative_count = 0;

        const std::vector<ContrastiveExample> validation_examples =
            validation_dataset.get_batch(0, validation_dataset.size());

        for (const ContrastiveExample& example : validation_examples)
        {
            const Tensor first_embedding =
                model.encode(example.first_text);

            const Tensor second_embedding =
                model.encode(example.second_text);

            const float similarity =
                cosine_similarity(first_embedding, second_embedding);

            if (example.similar)
            {
                positive_similarity_sum += similarity;
                ++positive_count;
            }
            else
            {
                negative_similarity_sum += similarity;
                ++negative_count;
            }
        }

        if (positive_count == 0 || negative_count == 0)
        {
            throw std::runtime_error(
                "Validation requires both positive and negative pairs."
            );
        }

        const float average_positive_similarity =
            positive_similarity_sum / positive_count;

        const float average_negative_similarity =
            negative_similarity_sum / negative_count;

        const float similarity_difference =
            average_positive_similarity - average_negative_similarity;

        std::cout << "\nValidation results:\n";
        std::cout << "Positive pairs: " << positive_count << '\n';
        std::cout << "Negative pairs: " << negative_count << '\n';

        std::cout << "Average positive similarity: "
                  << average_positive_similarity << '\n';

        std::cout << "Average negative similarity: "
                  << average_negative_similarity << '\n';

        std::cout << "Similarity difference: "
                  << similarity_difference << '\n';

        if (similarity_difference > 0.0f)
        {
            std::cout << "Validation: Positive pairs score higher.\n";
        }
        else
        {
            std::cout << "Validation: Model has not separated the pairs yet.\n";
        }

        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
}
