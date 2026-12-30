//17-12-26


#include "TextContrastiveTrainer.h"
#include "TrainableGradientDescent.h"
#include "MeanPooling.h"
#include "GRUEncoder.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    void check(bool condition, const std::string& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    void prepare_vocabulary(
        TextTokenizer& tokenizer,
        Vocabulary& vocabulary
    )
    {
        const std::vector<std::string> training_texts = {
            "The cat sits.",
            "The dog runs.",
            "A cat runs.",
            "A dog sits."
        };

        for (const std::string& text : training_texts)
        {
            const std::vector<std::string> tokens =
                tokenizer.tokenize(text);

            for (const std::string& token : tokens)
            {
                vocabulary.addToken(token);
            }
        }

        vocabulary.freeze();
    }

    void test_constructor()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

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

        (void)trainer;
    }

    void test_similar_pair_training()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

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

        const float loss = trainer.train_step(
            "The cat sits.",
            "A cat sits.",
            true
        );

        check(
            std::isfinite(loss) && loss >= 0.0f,
            "Similar-pair training should return a finite non-negative loss."
        );
    }

    void test_dissimilar_pair_training()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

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

        const float loss = trainer.train_step(
            "The cat sits.",
            "The dog runs.",
            false
        );

        check(
            std::isfinite(loss) && loss >= 0.0f,
            "Dissimilar-pair training should return a finite non-negative loss."
        );
    }

    void test_empty_text_is_rejected()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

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

        bool exception_thrown = false;

        try
        {
            trainer.train_step(
                "",
                "The cat sits.",
                true
            );
        }
        catch (const std::invalid_argument&)
        {
            exception_thrown = true;
        }

        check(
            exception_thrown,
            "Trainer should reject an empty text."
        );
    }

    void test_embedding_weights_are_updated()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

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

        const float loss = trainer.train_step(
            "The cat sits.",
            "The dog runs.",
            true
        );

        const std::vector<float> weights_after =
            embedding.weights().data();

        check(
            std::isfinite(loss),
            "Training loss should be finite."
        );

        check(
            weights_before.size() == weights_after.size(),
            "Embedding weight count should remain unchanged."
        );

        bool weights_changed = false;

        for (std::size_t i = 0; i < weights_before.size(); ++i)
        {
            if (std::abs(weights_before[i] - weights_after[i]) > 1e-7f)
            {
                weights_changed = true;
                break;
            }
        }

        check(
            weights_changed,
            "Embedding weights should change after a training step."
        );
    }

        void test_gru_and_embedding_weights_are_updated()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

        constexpr std::size_t embedding_dim = 8;

        Embedding embedding(vocabulary.size(), embedding_dim, 42, 0);
        GRUEncoder encoder(embedding_dim, 42);
        TrainableGradientDescent optimizer(0.01f);

        TextContrastiveTrainer trainer(
            tokenizer,
            vocabulary,
            embedding,
            encoder,
            optimizer
        );

        const std::vector<float> embedding_before =
            embedding.weights().data();

        const auto gru_parameters_before = encoder.parameters();

        std::vector<std::vector<float>> gru_weights_before;

        for (const Parameter* parameter : gru_parameters_before)
        {
            gru_weights_before.push_back(parameter->value->data());
        }

        const float loss = trainer.train_step(
            "The cat sits.",
            "The dog runs.",
            true
        );

        check(
            std::isfinite(loss),
            "GRU training loss should be finite."
        );

        const std::vector<float> embedding_after =
            embedding.weights().data();

        bool embedding_changed = false;

        for (std::size_t i = 0; i < embedding_before.size(); ++i)
        {
            if (std::abs(embedding_before[i] - embedding_after[i]) > 1e-7f)
            {
                embedding_changed = true;
                break;
            }
        }

        check(
            embedding_changed,
            "Embedding weights should change during GRU training."
        );

        const auto gru_parameters_after = encoder.parameters();

        check(
            gru_parameters_before.size() == gru_parameters_after.size(),
            "GRU parameter count should remain unchanged."
        );

        bool gru_changed = false;

        for (std::size_t p = 0; p < gru_parameters_after.size(); ++p)
        {
            const auto& weights_after =
                gru_parameters_after[p]->value->data();

            for (std::size_t i = 0; i < weights_after.size(); ++i)
            {
                if (std::abs(
                        gru_weights_before[p][i] - weights_after[i]
                    ) > 1e-7f)
                {
                    gru_changed = true;
                    break;
                }
            }

            if (gru_changed)
            {
                break;
            }
        }

        check(
            gru_changed,
            "GRU parameters should change during training."
        );
    }

    void test_padding_embedding_remains_zero()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

        constexpr std::size_t embedding_dim = 8;

        Embedding embedding(vocabulary.size(), embedding_dim, 42, 0);
        MeanPooling pooling;
        TrainableGradientDescent optimizer(0.01f);

        TextContrastiveTrainer trainer(
            tokenizer,
            vocabulary,
            embedding,
            pooling,
            optimizer
        );

        trainer.train_step(
            "The cat sits.",
            "The dog runs.",
            true
        );

        const Tensor& weights = embedding.weights();
        const Tensor& gradients = embedding.gradients();

        for (std::size_t i = 0; i < embedding_dim; ++i)
        {
            check(
                weights.data()[i] == 0.0f,
                "Padding embedding weights should remain zero."
            );

            check(
                gradients.data()[i] == 0.0f,
                "Padding embedding gradients should remain zero."
            );
        }
    }

class CountingOptimizer : public TrainableOptimizer
    {
    public:
        void step(Trainable& model) override
        {
            ++step_count;
            optimizer_.step(model);
        }

        int step_count = 0;

    private:
        TrainableGradientDescent optimizer_{0.01f};
    };

    void test_batch_uses_single_optimizer_step()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

        Embedding embedding(vocabulary.size(), 8, 42, 0);
        MeanPooling pooling;
        CountingOptimizer optimizer;

        TextContrastiveTrainer trainer(
            tokenizer,
            vocabulary,
            embedding,
            pooling,
            optimizer
        );

        const std::vector<ContrastiveExample> examples = {
            {"The cat sits.", "A cat runs.", true},
            {"The dog runs.", "A dog sits.", false},
            {"The cat sits.", "The dog runs.", false}
        };

        const float loss = trainer.train_batch(examples);

        check(
            std::isfinite(loss) && loss >= 0.0f,
            "Batch training should return a finite non-negative loss."
        );

        check(
            optimizer.step_count == 1,
            "Batch training should call the optimizer exactly once."
        );
    }

    void test_duplicate_batch_matches_single_step()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

        constexpr std::size_t embedding_dim = 8;
        constexpr unsigned int seed = 42;

        Embedding single_embedding(
            vocabulary.size(), embedding_dim, seed, 0
        );

        Embedding batch_embedding(
            vocabulary.size(), embedding_dim, seed, 0
        );

        MeanPooling single_pooling;
        MeanPooling batch_pooling;

        TrainableGradientDescent single_optimizer(0.01f);
        TrainableGradientDescent batch_optimizer(0.01f);

        TextContrastiveTrainer single_trainer(
            tokenizer,
            vocabulary,
            single_embedding,
            single_pooling,
            single_optimizer
        );

        TextContrastiveTrainer batch_trainer(
            tokenizer,
            vocabulary,
            batch_embedding,
            batch_pooling,
            batch_optimizer
        );

        const float single_loss = single_trainer.train_step(
            "The cat sits.",
            "The dog runs.",
            true
        );

        const std::vector<ContrastiveExample> examples = {
            {"The cat sits.", "The dog runs.", true},
            {"The cat sits.", "The dog runs.", true}
        };

        const float batch_loss = batch_trainer.train_batch(examples);

        check(
            std::abs(single_loss - batch_loss) < 1e-6f,
            "Duplicate batch loss should match single-step loss."
        );

        const std::vector<float>& single_weights =
            single_embedding.weights().data();

        const std::vector<float>& batch_weights =
            batch_embedding.weights().data();

        check(
            single_weights.size() == batch_weights.size(),
            "Embedding weight counts should match."
        );

        for (std::size_t i = 0; i < single_weights.size(); ++i)
        {
            check(
                std::abs(single_weights[i] - batch_weights[i]) < 1e-6f,
                "Duplicate batch should produce the same weight update as one example."
            );
        }
    }

    void test_empty_batch_is_rejected()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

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

        bool exception_thrown = false;

        try
        {
            trainer.train_batch({});
        }
        catch (const std::invalid_argument&)
        {
            exception_thrown = true;
        }

        check(
            exception_thrown,
            "Trainer should reject an empty batch."
        );
    }

    void test_empty_text_in_batch_is_rejected()
    {
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        prepare_vocabulary(tokenizer, vocabulary);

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

        const std::vector<ContrastiveExample> examples = {
            {"The cat sits.", "The dog runs.", true},
            {"", "The cat sits.", false}
        };

        bool exception_thrown = false;

        try
        {
            trainer.train_batch(examples);
        }
        catch (const std::invalid_argument&)
        {
            exception_thrown = true;
        }

        check(
            exception_thrown,
            "Trainer should reject an empty text inside a batch."
        );
    }

}

int main()
{
    try
    {
        test_constructor();
        test_similar_pair_training();
        test_dissimilar_pair_training();
        test_empty_text_is_rejected();
        test_embedding_weights_are_updated();
        test_padding_embedding_remains_zero();
        test_duplicate_batch_matches_single_step();
        test_empty_batch_is_rejected();
        test_empty_text_in_batch_is_rejected();
        test_gru_and_embedding_weights_are_updated();

        std::cout << "All TextContrastiveTrainer tests passed.\n";
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "TextContrastiveTrainer test failed: "
                  << exception.what() << '\n';
        return 1;
    }
}
