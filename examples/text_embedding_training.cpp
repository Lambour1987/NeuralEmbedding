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
#include <unordered_set>
#include <algorithm>
#include <cstdint>
#include <limits>

struct ValidationResult
{
    std::string first_text;
    std::string second_text;
    bool expected_similar;
    float similarity;
};

int main(int argc, char* argv[])
{
    if (argc != 4 && argc != 5)
    {
        std::cerr
            << "Usage: text_embedding_training "
            << "<training.csv> <holdout.csv> <model.bin> [seed]\n";
        return 1;
    }

    try
    {
        const std::string training_path = argv[1];
        const std::string holdout_path = argv[2];
        const std::string model_path = argv[3];

        std::uint32_t seed = 42;

        if (argc == 5)
        {
            const unsigned long parsed_seed = std::stoul(argv[4]);

            if (parsed_seed > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::out_of_range("Seed exceeds uint32_t range.");
            }

            seed = static_cast<std::uint32_t>(parsed_seed);
        }

        // 1. Load training and independent holdout datasets.
        ContrastiveDatasetLoader loader;

        ContrastiveDataset training_dataset = loader.load(training_path);
        ContrastiveDataset validation_dataset = loader.load(holdout_path);

        if (training_dataset.empty())
        {
            throw std::runtime_error("Training dataset is empty.");
        }

        if (validation_dataset.empty())
        {
            throw std::runtime_error("Holdout dataset is empty.");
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
            seed,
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

        std::size_t total_validation_tokens = 0;
        std::size_t unknown_validation_tokens = 0;
        std::unordered_set<std::string> unique_unknown_tokens;

        std::size_t positive_count = 0;
        std::size_t negative_count = 0;
        std::vector<ValidationResult> validation_results;

        const std::vector<ContrastiveExample> validation_examples =
            validation_dataset.get_batch(0, validation_dataset.size());

        for (const ContrastiveExample& example : validation_examples)
        {
            const std::vector<std::string> first_tokens =
            tokenizer.tokenize(example.first_text);

            const std::vector<std::string> second_tokens =
                tokenizer.tokenize(example.second_text);

            for (const std::string& token : first_tokens)
            {
                ++total_validation_tokens;

                if (vocabulary.getId(token) == vocabulary.getId("<UNK>"))
                {
                    ++unknown_validation_tokens;
                    unique_unknown_tokens.insert(token);
                }
            }

            for (const std::string& token : second_tokens)
            {
                ++total_validation_tokens;

                if (vocabulary.getId(token) == vocabulary.getId("<UNK>"))
                {
                    ++unknown_validation_tokens;
                    unique_unknown_tokens.insert(token);
                }
            }

            const Tensor first_embedding =
                model.encode(example.first_text);

            const Tensor second_embedding =
                model.encode(example.second_text);

            const float similarity =
                cosine_similarity(first_embedding, second_embedding);

                validation_results.push_back({
                example.first_text,
                example.second_text,
                example.similar,
                similarity
            });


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

        const float unknown_token_percentage =
        total_validation_tokens == 0
            ? 0.0f
            : 100.0f * static_cast<float>(unknown_validation_tokens) /
            static_cast<float>(total_validation_tokens);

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

        std::size_t ranking_correct = 0;
        std::size_t ranking_total = 0;

        for (const ValidationResult& positive : validation_results)
        {
            if (!positive.expected_similar)
            {
                continue;
            }

            for (const ValidationResult& negative : validation_results)
            {
                if (negative.expected_similar)
                {
                    continue;
                }

                ++ranking_total;

                if (positive.similarity > negative.similarity)
                {
                    ++ranking_correct;
                }
            }
        }

        const float pairwise_ranking_accuracy =
            ranking_total == 0
                ? 0.0f
                : 100.0f * static_cast<float>(ranking_correct) /
                static_cast<float>(ranking_total);

        std::vector<std::string> sorted_unknown_tokens(
            unique_unknown_tokens.begin(),
            unique_unknown_tokens.end()
        );

        std::sort(
            sorted_unknown_tokens.begin(),
            sorted_unknown_tokens.end()
        );

        std::cout << "\nValidation results:\n";

        std::cout << "\nIndividual pair results:\n";

        for (std::size_t i = 0; i < validation_results.size(); ++i)
        {
            const ValidationResult& result = validation_results[i];

            std::cout << "\nPair " << (i + 1) << '\n';

            std::cout << "Type: "
                    << (result.expected_similar ? "POSITIVE" : "NEGATIVE")
                    << '\n';

            std::cout << "First: " << result.first_text << '\n';
            std::cout << "Second: " << result.second_text << '\n';

            std::cout << "Similarity: " << result.similarity << '\n';

        }

        std::cout << "Total validation tokens: "
                << total_validation_tokens << '\n';

        std::cout << "Unknown validation tokens: "
                << unknown_validation_tokens << '\n';

        std::cout << "Unique unknown tokens: "
          << unique_unknown_tokens.size() << '\n';

        std::cout << "\nUnique unknown token list:\n";

        for (const std::string& token : sorted_unknown_tokens)
        {
            std::cout << "  " << token << '\n';
        }

        std::cout << "Unknown token percentage: "
                << unknown_token_percentage << "%\n";

        std::cout << "Positive pairs: " << positive_count << '\n';
        std::cout << "Negative pairs: " << negative_count << '\n';

        std::cout << "Average positive similarity: "
                  << average_positive_similarity << '\n';

        std::cout << "Average negative similarity: "
                  << average_negative_similarity << '\n';

        std::cout << "Similarity difference: "
                  << similarity_difference << '\n';

        std::cout << "Pairwise ranking: "
          << ranking_correct << " / "
          << ranking_total << '\n';

        std::cout << "Pairwise ranking accuracy: "
          << pairwise_ranking_accuracy << "%\n";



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
