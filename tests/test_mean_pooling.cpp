//17-12-26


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

    void check_close(
        float actual,
        float expected,
        const std::string& message,
        float tolerance = 1e-5f
    )
    {
        if (std::fabs(actual - expected) > tolerance)
        {
            throw std::runtime_error(
                message +
                " Expected: " + std::to_string(expected) +
                ", actual: " + std::to_string(actual)
            );
        }
    }

    void test_forward_mean()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {
                1.0f, 2.0f,
                3.0f, 4.0f,
                5.0f, 6.0f
            },
            {3, 2}
        );

        Tensor result = pooling.forward(
            embeddings,
            {1, 2, 3},
            std::nullopt
        );

        check(
            result.shape() == std::vector<std::size_t>{2},
            "Forward should return a one-dimensional sentence embedding."
        );

        check_close(result.data()[0], 3.0f, "Incorrect first mean.");
        check_close(result.data()[1], 4.0f, "Incorrect second mean.");
    }

    void test_forward_ignores_padding()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {
                100.0f, 100.0f,
                2.0f, 4.0f,
                4.0f, 6.0f
            },
            {3, 2}
        );

        Tensor result = pooling.forward(
            embeddings,
            {0, 1, 2},
            0
        );

        check_close(result.data()[0], 3.0f, "Padding affected the first mean.");
        check_close(result.data()[1], 5.0f, "Padding affected the second mean.");
    }

    void test_backward_distributes_gradients()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {
                1.0f, 2.0f,
                3.0f, 4.0f,
                5.0f, 6.0f
            },
            {3, 2}
        );

        pooling.forward(embeddings, {1, 2, 3}, std::nullopt);

        Tensor sentence_gradient(
            {6.0f, 9.0f},
            {2}
        );

        Tensor result = pooling.backward(sentence_gradient);

        check(
            result.shape() == std::vector<std::size_t>{3, 2},
            "Backward should return gradients with the original token shape."
        );

        for (std::size_t token = 0; token < 3; ++token)
        {
            check_close(result.data()[token * 2], 2.0f,
                        "Incorrect distributed first gradient.");
            check_close(result.data()[token * 2 + 1], 3.0f,
                        "Incorrect distributed second gradient.");
        }
    }

    void test_backward_padding_gradient_is_zero()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {
                100.0f, 100.0f,
                2.0f, 4.0f,
                4.0f, 6.0f
            },
            {3, 2}
        );

        pooling.forward(embeddings, {0, 1, 2}, 0);

        Tensor sentence_gradient({8.0f, 12.0f}, {2});
        Tensor result = pooling.backward(sentence_gradient);

        check_close(result.data()[0], 0.0f, "Padding gradient should be zero.");
        check_close(result.data()[1], 0.0f, "Padding gradient should be zero.");

        check_close(result.data()[2], 4.0f, "Incorrect first valid-token gradient.");
        check_close(result.data()[3], 6.0f, "Incorrect first valid-token gradient.");

        check_close(result.data()[4], 4.0f, "Incorrect second valid-token gradient.");
        check_close(result.data()[5], 6.0f, "Incorrect second valid-token gradient.");
    }

    void test_forward_rejects_only_padding()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {1.0f, 2.0f, 3.0f, 4.0f},
            {2, 2}
        );

        bool threw = false;

        try
        {
            pooling.forward(embeddings, {0, 0}, 0);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(threw, "A sequence containing only padding should be rejected.");
    }

    void test_forward_rejects_invalid_shapes()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {1.0f, 2.0f, 3.0f},
            {3}
        );

        bool threw = false;

        try
        {
            pooling.forward(embeddings, {1, 2, 3}, std::nullopt);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(threw, "Forward should reject embeddings with an invalid rank.");
    }

    void test_forward_rejects_token_count_mismatch()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {1.0f, 2.0f, 3.0f, 4.0f},
            {2, 2}
        );

        bool threw = false;

        try
        {
            pooling.forward(embeddings, {1}, std::nullopt);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(threw, "Forward should reject a token count mismatch.");
    }

    void test_backward_requires_forward()
    {
        MeanPooling pooling;

        Tensor gradient({1.0f, 2.0f}, {2});

        bool threw = false;

        try
        {
            pooling.backward(gradient);
        }
        catch (const std::logic_error&)
        {
            threw = true;
        }

        check(threw, "Backward should require a successful forward pass.");
    }

    void test_backward_rejects_wrong_gradient_shape()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {1.0f, 2.0f, 3.0f, 4.0f},
            {2, 2}
        );

        pooling.forward(embeddings, {1, 2}, std::nullopt);

        Tensor wrong_gradient({1.0f, 2.0f, 3.0f}, {3});

        bool threw = false;

        try
        {
            pooling.backward(wrong_gradient);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(threw, "Backward should reject an incorrect gradient shape.");
    }
        void test_failed_forward_preserves_previous_cache()
    {
        MeanPooling pooling;

        Tensor embeddings(
            {
                1.0f, 2.0f,
                3.0f, 4.0f,
                5.0f, 6.0f
            },
            {3, 2}
        );

        pooling.forward(embeddings, {1, 2, 3}, std::nullopt);

        Tensor invalid_embeddings(
            {1.0f, 2.0f, 3.0f},
            {3}
        );

        bool threw = false;

        try
        {
            pooling.forward(
                invalid_embeddings,
                {1, 2, 3},
                std::nullopt
            );
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(threw, "Invalid forward should throw.");

        Tensor sentence_gradient({6.0f, 9.0f}, {2});
        Tensor result = pooling.backward(sentence_gradient);

        check(
            result.shape() == std::vector<std::size_t>{3, 2},
            "Backward should use the previous successful forward cache."
        );

        for (std::size_t token = 0; token < 3; ++token)
        {
            check_close(
                result.data()[token * 2],
                2.0f,
                "Previous cache first gradient was not preserved."
            );

            check_close(
                result.data()[token * 2 + 1],
                3.0f,
                "Previous cache second gradient was not preserved."
            );
        }
    }
}





int main()
{
    try
    {
        test_forward_mean();
        test_forward_ignores_padding();
        test_backward_distributes_gradients();
        test_backward_padding_gradient_is_zero();
        test_forward_rejects_only_padding();
        test_forward_rejects_invalid_shapes();
        test_forward_rejects_token_count_mismatch();
        test_backward_requires_forward();
        test_backward_rejects_wrong_gradient_shape();
        test_failed_forward_preserves_previous_cache();

        std::cout << "All MeanPooling tests passed.\n";
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "MeanPooling test failed: "
                  << exception.what() << '\n';
        return 1;
    }
}
