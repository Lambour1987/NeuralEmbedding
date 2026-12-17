//17-12-26


#include "TextContrastiveTrainer.h"
#include "TrainableGradientDescent.h"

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
