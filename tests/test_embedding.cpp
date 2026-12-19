//12-12-2026

#include "Embedding.h"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>
#include <limits>
#include <utility>

void check(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}
void check_close(
    float actual,
    float expected,
    const char* message
)
{
    constexpr float tolerance = 1e-6f;

    check(
        std::abs(actual - expected) <= tolerance,
        message
    );
}

int main()
{
    // Constructor and dimensions
    {
        Embedding embedding(10, 4);

        check(
            embedding.vocabulary_size() == 10,
            "Vocabulary size incorrect."
        );

        check(
            embedding.embedding_dim() == 4,
            "Embedding dimension incorrect."
        );

        check(
            embedding.weights().shape() ==
                std::vector<std::size_t>{10, 4},
            "Weight shape incorrect."
        );

        check(
            embedding.gradients().shape() ==
                std::vector<std::size_t>{10, 4},
            "Gradient shape incorrect."
        );
    }

    // Reject zero dimensions
    {
        bool vocabulary_error = false;
        bool embedding_error = false;

        try
        {
            Embedding invalid(0, 4);
        }
        catch (const std::invalid_argument&)
        {
            vocabulary_error = true;
        }

        try
        {
            Embedding invalid(10, 0);
        }
        catch (const std::invalid_argument&)
        {
            embedding_error = true;
        }

        check(vocabulary_error, "Zero vocabulary size was accepted.");
        check(embedding_error, "Zero embedding dimension was accepted.");
    }

    // Deterministic initialization
    {
        Embedding first(10, 4, 42, std::nullopt);
        Embedding second(10, 4, 42, std::nullopt);

        check(
            first.weights().data() == second.weights().data(),
            "Same seed should produce identical weights."
        );
    }

    // Gradients initialized to zero
    {
        Embedding embedding(10, 4);

        for (float gradient : embedding.gradients().data())
        {
            check(
                gradient == 0.0f,
                "Gradients should initially be zero."
            );
        }
    }

    // Padding row initialized to zero
    {
        Embedding embedding(10, 4, 42, 0);

        const auto& weights = embedding.weights().data();

        for (std::size_t d = 0; d < embedding.embedding_dim(); ++d)
        {
            check(
                weights[d] == 0.0f,
                "Padding row should initially be zero."
            );
        }
    }

    // Reject invalid padding indices
    {
        bool negative_error = false;
        bool upper_bound_error = false;

        try
        {
            Embedding invalid(10, 4, 42, -1);
        }
        catch (const std::out_of_range&)
        {
            negative_error = true;
        }

        try
        {
            Embedding invalid(10, 4, 42, 10);
        }
        catch (const std::out_of_range&)
        {
            upper_bound_error = true;
        }

        check(negative_error, "Negative padding index was accepted.");
        check(upper_bound_error, "Out-of-range padding index was accepted.");
    }

        // Forward pass: single sequence
    {
        Embedding embedding(10, 4, 42, std::nullopt);

        const std::vector<int> token_ids = {2, 5, 2};

        Tensor output = embedding.forward(token_ids);

        check(
            output.shape() == std::vector<std::size_t>{3, 4},
            "Single sequence output shape incorrect."
        );

        const auto& weights = embedding.weights().data();
        const auto& result = output.data();

        for (std::size_t token = 0; token < token_ids.size(); ++token)
        {
            const std::size_t weight_offset =
                static_cast<std::size_t>(token_ids[token]) * 4;

            const std::size_t output_offset = token * 4;

            for (std::size_t d = 0; d < 4; ++d)
            {
                check_close(
                    result[output_offset + d],
                    weights[weight_offset + d],
                    "Single sequence returned incorrect embedding."
                );
            }
        }
    }

        // Forward pass: batch
    {
        Embedding embedding(10, 4, 42, std::nullopt);

        const std::vector<std::vector<int>> batch = {
            {1, 2, 3},
            {4, 5, 6}
        };

        Tensor output = embedding.forward(batch);

        check(
            output.shape() == std::vector<std::size_t>{2, 3, 4},
            "Batch output shape incorrect."
        );

        const auto& weights = embedding.weights().data();
        const auto& result = output.data();

        for (std::size_t b = 0; b < batch.size(); ++b)
        {
            for (std::size_t token = 0; token < batch[b].size(); ++token)
            {
                const std::size_t weight_offset =
                    static_cast<std::size_t>(batch[b][token]) * 4;

                const std::size_t output_offset =
                    (b * 3 + token) * 4;

                for (std::size_t d = 0; d < 4; ++d)
                {
                    check_close(
                        result[output_offset + d],
                        weights[weight_offset + d],
                        "Batch returned incorrect embedding."
                    );
                }
            }
        }
    }

        // Reject invalid token IDs
    {
        Embedding embedding(10, 4);

        bool negative_error = false;
        bool upper_bound_error = false;

        try
        {
            embedding.forward(std::vector<int>{1, -1, 2});
        }
        catch (const std::out_of_range&)
        {
            negative_error = true;
        }

        try
        {
            embedding.forward(std::vector<int>{1, 10, 2});
        }
        catch (const std::out_of_range&)
        {
            upper_bound_error = true;
        }

        check(negative_error, "Negative token ID was accepted.");
        check(upper_bound_error, "Out-of-range token ID was accepted.");
    }

        // Reject empty sequences and batches
    {
        Embedding embedding(10, 4);

        bool empty_sequence_error = false;
        bool empty_batch_error = false;

        try
        {
            embedding.forward(std::vector<int>{});
        }
        catch (const std::invalid_argument&)
        {
            empty_sequence_error = true;
        }

        try
        {
            embedding.forward(std::vector<std::vector<int>>{});
        }
        catch (const std::invalid_argument&)
        {
            empty_batch_error = true;
        }

        check(empty_sequence_error, "Empty sequence was accepted.");
        check(empty_batch_error, "Empty batch was accepted.");
    }

        // Reject batches with unequal sequence lengths
    {
        Embedding embedding(10, 4);

        bool error_detected = false;

        try
        {
            embedding.forward({
                {1, 2, 3},
                {4, 5}
            });
        }
        catch (const std::invalid_argument&)
        {
            error_detected = true;
        }

        check(
            error_detected,
            "Batch with unequal sequence lengths was accepted."
        );
    }

        // Backward pass: gradients assigned to correct token rows
    {
        Embedding embedding(10, 2, 42, std::nullopt);

        embedding.forward(std::vector<int>{2, 5});

        Tensor output_gradients(
            {
                1.0f, 2.0f,
                3.0f, 4.0f
            },
            {2, 2}
        );

        embedding.backward(output_gradients);

        const auto& gradients = embedding.gradients().data();

        // Token 2
        check_close(gradients[4], 1.0f,
            "Token 2 gradient dimension 0 incorrect.");
        check_close(gradients[5], 2.0f,
            "Token 2 gradient dimension 1 incorrect.");

        // Token 5
        check_close(gradients[10], 3.0f,
            "Token 5 gradient dimension 0 incorrect.");
        check_close(gradients[11], 4.0f,
            "Token 5 gradient dimension 1 incorrect.");

        // Unused token
        check_close(gradients[0], 0.0f,
            "Unused token should have zero gradients.");
        check_close(gradients[1], 0.0f,
            "Unused token should have zero gradients.");
    }

            // Backward pass: batch gradients are assigned to correct token rows
    {
        Embedding embedding(10, 2, 42, std::nullopt);

        const std::vector<std::vector<int>> batch = {
            {2, 5},
            {2, 3}
        };

        embedding.forward(batch);

        Tensor output_gradients(
            {
                1.0f, 2.0f,  // Token 2, sequence 1
                3.0f, 4.0f,  // Token 5, sequence 1
                5.0f, 6.0f,  // Token 2, sequence 2
                7.0f, 8.0f   // Token 3, sequence 2
            },
            {2, 2, 2}
        );

        embedding.backward(output_gradients);

        const auto& gradients = embedding.gradients().data();

        // Token 2 appears in both sequences: [1, 2] + [5, 6] = [6, 8]
        check_close(gradients[4], 6.0f,
            "Batch token 2 gradient dimension 0 incorrect.");
        check_close(gradients[5], 8.0f,
            "Batch token 2 gradient dimension 1 incorrect.");

        // Token 5 appears once.
        check_close(gradients[10], 3.0f,
            "Batch token 5 gradient dimension 0 incorrect.");
        check_close(gradients[11], 4.0f,
            "Batch token 5 gradient dimension 1 incorrect.");

        // Token 3 appears once.
        check_close(gradients[6], 7.0f,
            "Batch token 3 gradient dimension 0 incorrect.");
        check_close(gradients[7], 8.0f,
            "Batch token 3 gradient dimension 1 incorrect.");
    }


        // Backward pass: repeated tokens accumulate gradients
    {
        Embedding embedding(10, 2, 42, std::nullopt);

        embedding.forward(std::vector<int>{2, 5, 2});

        Tensor output_gradients(
            {
                1.0f, 2.0f,
                3.0f, 4.0f,
                5.0f, 6.0f
            },
            {3, 2}
        );

        embedding.backward(output_gradients);

        const auto& gradients = embedding.gradients().data();

        // Token 2 appears twice:
        // [1, 2] + [5, 6] = [6, 8]
        check_close(gradients[4], 6.0f,
            "Repeated token gradient dimension 0 incorrect.");
        check_close(gradients[5], 8.0f,
            "Repeated token gradient dimension 1 incorrect.");

        // Token 5 appears once.
        check_close(gradients[10], 3.0f,
            "Token 5 gradient dimension 0 incorrect.");
        check_close(gradients[11], 4.0f,
            "Token 5 gradient dimension 1 incorrect.");
    }

        // Backward pass: gradient accumulation across passes
    {
        Embedding embedding(10, 2, 42, std::nullopt);

        // First forward and backward pass
        embedding.forward(std::vector<int>{2});

        Tensor first_gradients(
            {1.0f, 2.0f},
            {1, 2}
        );

        embedding.backward(first_gradients);

        // Second forward and backward pass
        embedding.forward(std::vector<int>{2});

        Tensor second_gradients(
            {3.0f, 4.0f},
            {1, 2}
        );

        embedding.backward(second_gradients, true);

        const auto& gradients = embedding.gradients().data();

        check_close(
            gradients[4],
            4.0f,
            "Accumulated gradient dimension 0 incorrect."
        );

        check_close(
            gradients[5],
            6.0f,
            "Accumulated gradient dimension 1 incorrect."
        );
    }

    // Test that an invalid parameter shape leaves weights unchanged.
{
    Embedding embedding(5, 2, 42, std::nullopt);

    const std::vector<float> original_weights =
        embedding.weights().data();

    Tensor invalid_weights(
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
        {3, 2}
    );

    bool exception_thrown = false;

    try
    {
        embedding.apply_parameter_update(std::move(invalid_weights));
    }
    catch (const std::invalid_argument&)
    {
        exception_thrown = true;
    }

    check(
        exception_thrown,
        "Invalid parameter shape should throw invalid_argument"
    );

    check(
        embedding.weights().data() == original_weights,
        "Invalid parameter shape should leave weights unchanged"
    );
}

// Test that non-finite parameter values are rejected.
{
    Embedding embedding(5, 2, 42, std::nullopt);

    const std::vector<float> original_weights =
        embedding.weights().data();

    Tensor invalid_weights(
        {
            1.0f, 2.0f,
            std::numeric_limits<float>::quiet_NaN(), 4.0f,
            5.0f, 6.0f,
            7.0f, 8.0f,
            9.0f, 10.0f
        },
        {5, 2}
    );

    bool exception_thrown = false;

    try
    {
        embedding.apply_parameter_update(std::move(invalid_weights));
    }
    catch (const std::invalid_argument&)
    {
        exception_thrown = true;
    }

    check(
        exception_thrown,
        "Non-finite parameter values should throw invalid_argument"
    );

    check(
        embedding.weights().data() == original_weights,
        "Non-finite parameter values should leave weights unchanged"
    );
}

    // Test that infinite parameter values are rejected.
    {
        Embedding embedding(5, 2, 42, std::nullopt);

        const std::vector<float> original_weights =
            embedding.weights().data();

        Tensor invalid_weights(
            {
                1.0f, 2.0f,
                3.0f, 4.0f,
                5.0f, 6.0f,
                std::numeric_limits<float>::infinity(), 8.0f,
                9.0f, 10.0f
            },
            {5, 2}
        );

        bool exception_thrown = false;

        try
        {
            embedding.apply_parameter_update(std::move(invalid_weights));
        }
        catch (const std::invalid_argument&)
        {
            exception_thrown = true;
        }

        check(
            exception_thrown,
            "Infinite parameter values should throw invalid_argument"
        );

        check(
            embedding.weights().data() == original_weights,
            "Infinite parameter values should leave weights unchanged"
        );
    }

    // Test that parameter updates preserve a zero padding row.
    {
        Embedding embedding(5, 2, 42, 0);

        Tensor updated_weights(
            {
                99.0f, 99.0f,
                3.0f, 4.0f,
                5.0f, 6.0f,
                7.0f, 8.0f,
                9.0f, 10.0f
            },
            {5, 2}
        );

        embedding.apply_parameter_update(std::move(updated_weights));

        check(
            embedding.weights().data()[0] == 0.0f &&
            embedding.weights().data()[1] == 0.0f,
            "Parameter update should preserve zero padding weights"
        );

        check(
            embedding.weights().data()[2] == 3.0f &&
            embedding.weights().data()[3] == 4.0f,
            "Parameter update should apply non-padding weights"
        );
    }

        // Backward pass: padding tokens do not receive gradients
    {
        Embedding embedding(10, 2, 42, 0);

        embedding.forward(std::vector<int>{2, 0, 5, 0});

        Tensor output_gradients(
            {
                1.0f, 2.0f,
                3.0f, 4.0f,
                5.0f, 6.0f,
                7.0f, 8.0f
            },
            {4, 2}
        );

        embedding.backward(output_gradients);

        const auto& gradients = embedding.gradients().data();

        // Padding token 0 must remain zero.
        check_close(gradients[0], 0.0f,
            "Padding gradient dimension 0 should be zero.");
        check_close(gradients[1], 0.0f,
            "Padding gradient dimension 1 should be zero.");

        // Token 2
        check_close(gradients[4], 1.0f,
            "Token 2 gradient incorrect.");

        // Token 5
        check_close(gradients[10], 5.0f,
                "Token 5 gradient incorrect.");
        }

            // Zero gradients
        {
            Embedding embedding(10, 2, 42, std::nullopt);

            embedding.forward(std::vector<int>{2});

            Tensor output_gradients(
                {1.0f, 2.0f},
                {1, 2}
            );

            embedding.backward(output_gradients);

            // Test applying a valid parameter update.
    {
        Embedding padding_embedding(5, 2, 42, std::nullopt);

        Tensor updated_weights(
            {
                1.0f, 2.0f,
                3.0f, 4.0f,
                5.0f, 6.0f,
                7.0f, 8.0f,
                9.0f, 10.0f
            },
            {5, 2}
        );

    padding_embedding.apply_parameter_update(std::move(updated_weights));

    check(
        padding_embedding.weights().data() ==
            std::vector<float>{
                1.0f, 2.0f,
                3.0f, 4.0f,
                5.0f, 6.0f,
                7.0f, 8.0f,
                9.0f, 10.0f
            },
        "Valid parameter update should replace embedding weights"
    );
}

        embedding.zero_grad();

        for (float gradient : embedding.gradients().data())
        {
            check(
                gradient == 0.0f,
                "zero_grad should reset all gradients."
            );
        }
    }

        // Reject backward without a successful forward pass
    {
        Embedding embedding(10, 2, 42, std::nullopt);

        bool error_detected = false;

        try
        {
            Tensor gradients({1.0f, 2.0f}, {1, 2});
            embedding.backward(gradients);
        }
        catch (const std::logic_error&)
        {
            error_detected = true;
        }

        check(
            error_detected,
            "Backward without forward should be rejected."
        );
    }

        // Reject incorrect gradient shape
    {
        Embedding embedding(10, 2, 42, std::nullopt);

        embedding.forward(std::vector<int>{2, 5});

        bool error_detected = false;

        try
        {
            Tensor gradients(
                {1.0f, 2.0f, 3.0f},
                {3, 1}
            );

            embedding.backward(gradients);
        }
        catch (const std::invalid_argument&)
        {
            error_detected = true;
        }

        check(
            error_detected,
            "Incorrect gradient shape should be rejected."
        );
    }

       
    // Preserve gradients when backward fails
    {
        Embedding embedding(10, 2, 42, std::nullopt);

        // First pass: store a very large gradient for token 2.
        embedding.forward(std::vector<int>{2});

        const float max_value = std::numeric_limits<float>::max();

        Tensor valid_gradients(
            {max_value, 2.0f},
            {1, 2}
        );

        embedding.backward(valid_gradients);

        const std::vector<float> previous_gradients =
            embedding.gradients().data();

        // Second pass: use the same token again.
        embedding.forward(std::vector<int>{2});

        // Adding max_value to max_value must overflow.
        Tensor invalid_gradients(
            {max_value, 3.0f},
            {1, 2}
        );

        bool error_detected = false;

        try
        {
            embedding.backward(invalid_gradients, true);
        }
        catch (const std::overflow_error&)
        {
            error_detected = true;
        }

        check(
            error_detected,
            "Non-finite accumulated gradients should be rejected."
        );

        check(
            embedding.gradients().data() == previous_gradients,
            "Failed backward pass modified existing gradients."
        );
    }

        // Trainable parameter access
    {
        Embedding embedding(10, 4);

        const std::vector<Parameter*> parameters =
            embedding.parameters();

        check(
            parameters.size() == 1,
            "Embedding should expose exactly one parameter."
        );

        check(
            parameters[0] != nullptr,
            "Embedding parameter should not be null."
        );

        check(
            parameters[0]->name == "embedding.weights",
            "Embedding parameter name incorrect."
        );

        check(
            parameters[0]->value == &embedding.weights(),
            "Parameter should reference embedding weights."
        );

        check(
            parameters[0]->gradient == &embedding.gradients(),
            "Parameter should reference embedding gradients."
        );

        parameters[0]->validate();
    }

        // Copy constructor
    {
        Embedding original(10, 4, 42, std::nullopt);
        Embedding copied(original);

        check(
            copied.weights().data() == original.weights().data(),
            "Copy constructor should copy weights."
        );

        check(
            copied.gradients().data() == original.gradients().data(),
            "Copy constructor should copy gradients."
        );

        const auto parameters = copied.parameters();

        check(parameters.size() == 1,
            "Copied embedding should expose one parameter.");

        check(parameters[0]->name == "embedding.weights",
            "Copied parameter name incorrect.");

        check(parameters[0]->value == &copied.weights(),
            "Copied parameter should reference copied weights.");

        check(parameters[0]->gradient == &copied.gradients(),
            "Copied parameter should reference copied gradients.");

        parameters[0]->validate();

        // Changing the copy must not change the original.
        std::vector<float> changed_weights = copied.weights().data();
        changed_weights[0] += 1.0f;

        copied.apply_parameter_update(
            Tensor(std::move(changed_weights), {10, 4})
        );

        check(
            copied.weights().data() != original.weights().data(),
            "Changing copied weights should not affect the original."
        );
    }

    // Copy assignment
    {
        Embedding original(10, 4, 42, std::nullopt);
        Embedding assigned(5, 2, 123, std::nullopt);

        assigned = original;

        check(
            assigned.weights().data() == original.weights().data(),
            "Copy assignment should copy weights."
        );

        check(
            assigned.vocabulary_size() == original.vocabulary_size(),
            "Copy assignment should copy vocabulary size."
        );

        check(
            assigned.embedding_dim() == original.embedding_dim(),
            "Copy assignment should copy embedding dimension."
        );

        const auto parameters = assigned.parameters();

        check(parameters[0]->value == &assigned.weights(),
            "Copy assignment parameter should reference target weights.");

        check(parameters[0]->gradient == &assigned.gradients(),
            "Copy assignment parameter should reference target gradients.");

        parameters[0]->validate();

        // Self-copy assignment.
        assigned = assigned;

        check(
            assigned.parameters()[0]->value == &assigned.weights(),
            "Self-copy assignment corrupted parameter pointers."
        );
    }

    // Move constructor
    {
        Embedding original(10, 4, 42, std::nullopt);

        Embedding moved(std::move(original));

        const auto parameters = moved.parameters();

        check(
            parameters.size() == 1,
            "Moved embedding should expose one parameter."
        );

        check(
            parameters[0]->value == &moved.weights(),
            "Move constructor parameter should reference moved weights."
        );

        check(
            parameters[0]->gradient == &moved.gradients(),
            "Move constructor parameter should reference moved gradients."
        );

        parameters[0]->validate();

        check(
            moved.vocabulary_size() == 10 &&
            moved.embedding_dim() == 4,
            "Move constructor should preserve dimensions."
        );
    }

    // Move assignment
    {
        Embedding original(10, 4, 42, std::nullopt);
        Embedding moved(5, 2, 123, std::nullopt);

        moved = std::move(original);

        const auto parameters = moved.parameters();

        check(
            parameters.size() == 1,
            "Move-assigned embedding should expose one parameter."
        );

        check(
            parameters[0]->value == &moved.weights(),
            "Move assignment parameter should reference target weights."
        );

        check(
            parameters[0]->gradient == &moved.gradients(),
            "Move assignment parameter should reference target gradients."
        );

        parameters[0]->validate();

        check(
            moved.vocabulary_size() == 10 &&
            moved.embedding_dim() == 4,
            "Move assignment should preserve dimensions."
        );

        // Self-move assignment.
        moved = std::move(moved);

        check(
            moved.parameters()[0]->value == &moved.weights(),
            "Self-move assignment corrupted parameter pointers."
        );

        moved.parameters()[0]->validate();
    }

    // Copy constructor preserves the forward cache.
    {
        Embedding original(8, 3);

        const std::vector<int> input = {1, 2, 1};
        original.forward(input);

        Embedding copied(original);

        const std::vector<float> upstream_gradient = {
            1.0f, 1.0f, 1.0f,
            2.0f, 2.0f, 2.0f,
            3.0f, 3.0f, 3.0f
        };

        copied.backward(
            Tensor(upstream_gradient, {3, 3})
        );

        const auto& gradients = copied.gradients().data();

        check(gradients[3] == 4.0f,
            "Copied embedding should preserve cached input for backward.");

        check(gradients[6] == 2.0f,
            "Copied embedding should accumulate gradients for repeated tokens.");

        check(original.gradients().data()[3] == 0.0f,
            "Backward on copied embedding must not modify original gradients.");
    }

    // Move constructor preserves the forward cache.
    {
        Embedding original(8, 3);

        const std::vector<int> input = {1, 2, 1};
        original.forward(input);

        Embedding moved(std::move(original));

        const std::vector<float> upstream_gradient = {
            1.0f, 1.0f, 1.0f,
            2.0f, 2.0f, 2.0f,
            3.0f, 3.0f, 3.0f
        };

        moved.backward(
            Tensor(upstream_gradient, {3, 3})
        );

        const auto& gradients = moved.gradients().data();

        check(gradients[3] == 4.0f,
            "Moved embedding should preserve cached input for backward.");

        check(gradients[6] == 2.0f,
            "Moved embedding should accumulate gradients for repeated tokens.");
    }

    return 0;
}
