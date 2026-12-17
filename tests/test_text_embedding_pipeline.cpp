//17-12-26


#include "TextTokenizer.h"
#include "Vocabulary.h"
#include "Embedding.h"
#include "MeanPooling.h"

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

    void test_text_to_sentence_embedding()
    {
        // 1. Prepare example training text.
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        const std::vector<std::string> training_texts = {
            "The cat sits.",
            "The dog runs."
        };

        // 2. Build the vocabulary.
        for (const std::string& text : training_texts)
        {
            const std::vector<std::string> tokens =
                tokenizer.tokenize(text);

            for (const std::string& token : tokens)
            {
                vocabulary.addToken(token);
            }
        }

        check(
            vocabulary.size() > 4,
            "Vocabulary should contain the training tokens."
        );

        vocabulary.freeze();

        check(
            vocabulary.isFrozen(),
            "Vocabulary should be frozen."
        );

        // 3. Initialize the embedding using the final vocabulary size.
        constexpr std::size_t embedding_dim = 8;

        Embedding embedding(
            vocabulary.size(),
            embedding_dim,
            42,
            0
        );

        // 4. Convert one text into token IDs.
        const std::string input_text = "The cat sits.";

        const std::vector<std::string> tokens =
            tokenizer.tokenize(input_text);

        const std::vector<int> token_ids =
            vocabulary.encode(tokens);

        check(
            !token_ids.empty(),
            "Tokenization should produce token IDs."
        );

        check(
            token_ids.size() == tokens.size(),
            "Encoded token count should match the token count."
        );

        // 5. Convert token IDs into embedding vectors.
        Tensor token_embeddings = embedding.forward(token_ids);

        check(
            token_embeddings.shape() ==
                std::vector<std::size_t>{token_ids.size(), embedding_dim},
            "Embedding output should have shape [sequence_length, embedding_dim]."
        );

        // 6. Pool token vectors into one sentence embedding.
        MeanPooling pooling;

        Tensor sentence_embedding = pooling.forward(
            token_embeddings,
            token_ids,
            0
        );

        check(
            sentence_embedding.shape() ==
                std::vector<std::size_t>{embedding_dim},
            "Sentence embedding should have shape [embedding_dim]."
        );

        check(
            sentence_embedding.data().size() == embedding_dim,
            "Sentence embedding should contain the expected number of values."
        );

        for (const float value : sentence_embedding.data())
        {
            check(
                std::isfinite(value),
                "Sentence embedding must contain only finite values."
            );
        }
    }
}


    void test_sentence_gradient_to_embedding_gradients()
    {
        // 1. Prepare tokenizer and vocabulary.
        TextTokenizer tokenizer;
        Vocabulary vocabulary;

        const std::vector<std::string> training_texts = {
            "The cat sits.",
            "The dog runs."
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

        // 2. Initialize embedding.
        constexpr std::size_t embedding_dim = 8;

        Embedding embedding(
            vocabulary.size(),
            embedding_dim,
            42,
            0
        );

        MeanPooling pooling;

        const std::string input_text = "The cat sits.";

        const std::vector<std::string> tokens =
            tokenizer.tokenize(input_text);

        const std::vector<int> token_ids =
            vocabulary.encode(tokens);

        // 3. Clear previous gradients.
        embedding.zero_grad();

        // 4. Forward pass.
        Tensor token_embeddings =
            embedding.forward(token_ids);

        Tensor sentence_embedding =
            pooling.forward(token_embeddings, token_ids, 0);

        check(
            sentence_embedding.shape() ==
                std::vector<std::size_t>{embedding_dim},
            "Sentence embedding should have the expected shape."
        );

        // 5. Define an artificial sentence gradient.
        Tensor sentence_gradient(
            std::vector<float>(embedding_dim, 1.0f),
            {embedding_dim}
        );

        // 6. Backward through MeanPooling.
        Tensor token_gradients =
            pooling.backward(sentence_gradient);

        check(
            token_gradients.shape() ==
                std::vector<std::size_t>{
                    token_ids.size(),
                    embedding_dim
                },
            "Token gradients should have shape [sequence_length, embedding_dim]."
        );

        // 7. Backward through Embedding.
        embedding.backward(token_gradients);

        const Tensor& gradients = embedding.gradients();

        check(
            gradients.shape() ==
                std::vector<std::size_t>{
                    vocabulary.size(),
                    embedding_dim
                },
            "Embedding gradients should have shape [vocabulary_size, embedding_dim]."
        );

        // 8. Verify that gradients are finite.
        for (const float value : gradients.data())
        {
            check(
                std::isfinite(value),
                "Embedding gradients must contain only finite values."
            );
        }

        // 9. Verify expected gradients for each token.
        const float expected_gradient =
            1.0f / static_cast<float>(token_ids.size());

        for (const int token_id : token_ids)
        {
            for (std::size_t dimension = 0;
                 dimension < embedding_dim;
                 ++dimension)
            {
                const std::size_t index =
                    static_cast<std::size_t>(token_id) *
                    embedding_dim +
                    dimension;

                check(
                    std::abs(
                        gradients.data()[index] - expected_gradient
                    ) < 1e-5f,
                    "Token embedding gradient has an unexpected value."
                );
            }
        }

        // 10. Verify that the padding embedding has no gradient.
        for (std::size_t dimension = 0;
             dimension < embedding_dim;
             ++dimension)
        {
            check(
                gradients.data()[dimension] == 0.0f,
                "Padding embedding gradient should remain zero."
            );
        }
    }


int main()
{
    try
    {
        test_text_to_sentence_embedding();
        test_sentence_gradient_to_embedding_gradients();

        std::cout << "All TextEmbeddingPipeline tests passed.\n";
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "TextEmbeddingPipeline test failed: "
                  << exception.what() << '\n';
        return 1;
    }
}
