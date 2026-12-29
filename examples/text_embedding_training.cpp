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
#include <cstdint>
#include <limits>

struct ValidationResult
{
    std::string first_text;
    std::string second_text;
    bool expected_similar;
    float similarity;
};

struct EvaluationResult
{
    float average_positive_similarity = 0.0f;
    float average_negative_similarity = 0.0f;
    float similarity_difference = 0.0f;
    float pairwise_ranking_accuracy = 0.0f;

    std::size_t positive_count = 0;
    std::size_t negative_count = 0;
    std::size_t ranking_correct = 0;
    std::size_t ranking_total = 0;
};

EvaluationResult evaluate_model(
    TextEmbeddingModel& model,
    const ContrastiveDataset& dataset)
{
    EvaluationResult result;
    std::vector<ValidationResult> validation_results;

    const std::vector<ContrastiveExample> examples =
        dataset.get_batch(0, dataset.size());

    float positive_similarity_sum = 0.0f;
    float negative_similarity_sum = 0.0f;

    for (const ContrastiveExample& example : examples)
    {
        const Tensor first_embedding = model.encode(example.first_text);
        const Tensor second_embedding = model.encode(example.second_text);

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
            ++result.positive_count;
        }
        else
        {
            negative_similarity_sum += similarity;
            ++result.negative_count;
        }
    }

    if (result.positive_count == 0 || result.negative_count == 0)
    {
        throw std::runtime_error(
            "Evaluation requires both positive and negative pairs."
        );
    }

    result.average_positive_similarity =
        positive_similarity_sum / result.positive_count;

    result.average_negative_similarity =
        negative_similarity_sum / result.negative_count;

    result.similarity_difference =
        result.average_positive_similarity -
        result.average_negative_similarity;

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

            ++result.ranking_total;

            if (positive.similarity > negative.similarity)
            {
                ++result.ranking_correct;
            }
        }
    }

    if (result.ranking_total > 0)
    {
        result.pairwise_ranking_accuracy =
            100.0f *
            static_cast<float>(result.ranking_correct) /
            static_cast<float>(result.ranking_total);
    }

    return result;
}

void print_group_evaluation(
    const std::string& group_name,
    TextEmbeddingModel& model,
    const ContrastiveDataset& dataset)
{
    const auto examples =
        dataset.get_batch(0, dataset.size());

    std::size_t positive_count = 0;
    std::size_t negative_count = 0;

    for (const ContrastiveExample& example : examples)
    {
        if (example.similar)
            ++positive_count;
        else
            ++negative_count;
    }

    std::cout << "\n" << group_name << ":\n";
    std::cout << "Examples: " << dataset.size() << '\n';
    std::cout << "Positive pairs: " << positive_count << '\n';
    std::cout << "Negative pairs: " << negative_count << '\n';

    if (positive_count == 0 || negative_count == 0)
    {
        std::cout << "Evaluation skipped: both pair types are required.\n";
        return;
    }

    const EvaluationResult result =
        evaluate_model(model, dataset);

    std::cout << "Average positive similarity: "
              << result.average_positive_similarity << '\n';

    std::cout << "Average negative similarity: "
              << result.average_negative_similarity << '\n';

    std::cout << "Similarity difference: "
              << result.similarity_difference << '\n';

    std::cout << "Pairwise ranking: "
              << result.ranking_correct << " / "
              << result.ranking_total << '\n';

    std::cout << "Pairwise ranking accuracy: "
              << result.pairwise_ranking_accuracy << "%\n";
}

ContrastiveDataset create_known_vocabulary_dataset(
    const ContrastiveDataset& dataset,
    const TextTokenizer& tokenizer,
    const Vocabulary& vocabulary)
{
    ContrastiveDataset filtered_dataset;

    const int unknown_id = vocabulary.getId("<UNK>");

    const std::vector<ContrastiveExample> examples =
        dataset.get_batch(0, dataset.size());

    for (const ContrastiveExample& example : examples)
    {
        bool contains_unknown = false;

        const std::vector<std::string> first_tokens =
            tokenizer.tokenize(example.first_text);

        const std::vector<std::string> second_tokens =
            tokenizer.tokenize(example.second_text);

        for (const std::string& token : first_tokens)
        {
            if (vocabulary.getId(token) == unknown_id)
            {
                contains_unknown = true;
                break;
            }
        }

        if (!contains_unknown)
        {
            for (const std::string& token : second_tokens)
            {
                if (vocabulary.getId(token) == unknown_id)
                {
                    contains_unknown = true;
                    break;
                }
            }
        }

        if (!contains_unknown)
        {
            filtered_dataset.add(example);
        }
    }

    return filtered_dataset;
}

float calculate_unknown_token_percentage(
    const ContrastiveExample& example,
    const TextTokenizer& tokenizer,
    const Vocabulary& vocabulary)
{
    std::size_t total_tokens = 0;
    std::size_t unknown_tokens = 0;

    const int unknown_id = vocabulary.getId("<UNK>");

    const auto count_tokens = [&](const std::string& text)
    {
        const std::vector<std::string> tokens =
            tokenizer.tokenize(text);

        for (const std::string& token : tokens)
        {
            ++total_tokens;

            if (vocabulary.getId(token) == unknown_id)
            {
                ++unknown_tokens;
            }
        }
    };

    count_tokens(example.first_text);
    count_tokens(example.second_text);

    if (total_tokens == 0)
    {
        return 0.0f;
    }

    return 100.0f *
        static_cast<float>(unknown_tokens) /
        static_cast<float>(total_tokens);
}

ContrastiveDataset create_oov_bucket_dataset(
    const ContrastiveDataset& dataset,
    const TextTokenizer& tokenizer,
    const Vocabulary& vocabulary,
    float minimum_percentage,
    float maximum_percentage)
{
    ContrastiveDataset filtered_dataset;

    const auto examples =
        dataset.get_batch(0, dataset.size());

    for (const ContrastiveExample& example : examples)
    {
        const float unknown_percentage =
            calculate_unknown_token_percentage(
                example,
                tokenizer,
                vocabulary
            );

        if (unknown_percentage > minimum_percentage &&
            unknown_percentage <= maximum_percentage)
        {
            filtered_dataset.add(example);
        }
    }

    return filtered_dataset;
}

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


        // 2. Build vocabulary using training data only.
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

        // 3. Initialize embedding model and optimizer.
        constexpr std::size_t embedding_dimension = 8;
        constexpr std::size_t epochs = 100;
        constexpr std::size_t batch_size = 3;

        Embedding embedding(
            vocabulary.size(),
            embedding_dimension,
            seed,
            0
        );

        // Preserve the exact initial weights for baseline evaluation.
        Embedding baseline_embedding = embedding;

        // Save and reload the untrained baseline model.
        EmbeddingModelSerializer serializer;

        const std::string baseline_model_path =
            model_path + ".baseline";

        serializer.save(
            baseline_embedding,
            vocabulary,
            baseline_model_path
        );

        LoadedEmbeddingModel loaded_baseline =
            serializer.load(baseline_model_path);

        TextEmbeddingModel baseline_model(
            std::move(loaded_baseline)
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

        // 4. Train using training data only.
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

        // 5. Save and reload the trained model.
        serializer.save(embedding, vocabulary, model_path);

        std::cout << "Model saved to: " << model_path << '\n';

        LoadedEmbeddingModel loaded = serializer.load(model_path);
        TextEmbeddingModel model(std::move(loaded));

                const ContrastiveDataset known_vocabulary_dataset =
            create_known_vocabulary_dataset(
                validation_dataset,
                tokenizer,
                vocabulary
            );

        std::cout << "\nKnown-vocabulary holdout examples: "
                  << known_vocabulary_dataset.size()
                  << " / " << validation_dataset.size() << '\n';
        const ContrastiveDataset partial_oov_dataset =
            create_oov_bucket_dataset(
                validation_dataset,
                tokenizer,
                vocabulary,
                0.0f,
                60.0f
            );

        const ContrastiveDataset high_oov_dataset =
            create_oov_bucket_dataset(
                validation_dataset,
                tokenizer,
                vocabulary,
                60.0f,
                100.0f
            );

        std::cout << "Partial-OOV holdout examples: "
                << partial_oov_dataset.size() << '\n';

        std::cout << "High-OOV holdout examples: "
                << high_oov_dataset.size() << '\n';


                // 6. Evaluate training and holdout data using the same model.
        const EvaluationResult training_evaluation =
            evaluate_model(model, training_dataset);

        const EvaluationResult validation_evaluation =
            evaluate_model(model, validation_dataset);

            const EvaluationResult baseline_evaluation =
            evaluate_model(baseline_model, known_vocabulary_dataset);

            std::cout << "\n=== OOV GROUP EVALUATION ===\n";

        print_group_evaluation(
            "Group A - Known vocabulary",
            model,
            known_vocabulary_dataset
        );

        print_group_evaluation(
            "Group B - Partial OOV",
            model,
            partial_oov_dataset
        );

        print_group_evaluation(
            "Group C - High OOV",
            model,
            high_oov_dataset
        );

        std::cout << "\nTraining evaluation:\n";
        std::cout << "Average positive similarity: "
                  << training_evaluation.average_positive_similarity << '\n';
        std::cout << "Average negative similarity: "
                  << training_evaluation.average_negative_similarity << '\n';
        std::cout << "Similarity difference: "
                  << training_evaluation.similarity_difference << '\n';
        std::cout << "Pairwise ranking accuracy: "
                  << training_evaluation.pairwise_ranking_accuracy << "%\n";
        std::cout << "\nBaseline evaluation (untrained):\n";
        std::cout << "Pairwise ranking accuracy: "
          << baseline_evaluation.pairwise_ranking_accuracy << "%\n";

        std::cout << "\nHoldout evaluation:\n";
        std::cout << "Average positive similarity: "
                  << validation_evaluation.average_positive_similarity << '\n';
        std::cout << "Average negative similarity: "
                  << validation_evaluation.average_negative_similarity << '\n';
        std::cout << "Similarity difference: "
                  << validation_evaluation.similarity_difference << '\n';
        std::cout << "Pairwise ranking accuracy: "
                  << validation_evaluation.pairwise_ranking_accuracy << "%\n";
        std::cout << "\nTraining improvement over baseline: "
                  << validation_evaluation.pairwise_ranking_accuracy -
                    baseline_evaluation.pairwise_ranking_accuracy
                  << " percentage points\n";

        
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
}
