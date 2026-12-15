
//15-12-2026

#include "SelfAttention.h"

#include <iostream>
#include <stdexcept>
#include <cmath>
#include <cmath>
#include <limits>
#include <random>
#include <vector>


void test_deterministic_initialization()
{
    const std::size_t embedding_dim = 4;
    const std::size_t head_dim = 2;
    const std::size_t sequence_length = 3;

    Tensor input(
        {
            0.1f, 0.2f, 0.3f, 0.4f,
            0.5f, 0.6f, 0.7f, 0.8f,
            0.9f, 1.0f, 1.1f, 1.2f
        },
        {sequence_length, embedding_dim}
    );

    SelfAttention attention_a(embedding_dim, head_dim, 42);
    SelfAttention attention_b(embedding_dim, head_dim, 42);
    SelfAttention attention_c(embedding_dim, head_dim, 123);

    const Tensor output_a = attention_a.forward(input);
    const Tensor output_b = attention_b.forward(input);
    const Tensor output_c = attention_c.forward(input);

    if (output_a.data() != output_b.data()) {
        throw std::runtime_error(
            "Same seed must produce identical outputs"
        );
    }

    if (output_a.data() == output_c.data()) {
        throw std::runtime_error(
            "Different seeds should produce different outputs"
        );
    }
}


void test_invalid_input()
{
    SelfAttention attention(4, 2, 42);

    // Test 1: 1D input moet worden afgewezen.
    try {
        Tensor input({1.0f, 2.0f, 3.0f, 4.0f}, {4});
        attention.forward(input);

        throw std::runtime_error(
            "SelfAttention should reject 1D input"
        );
    }
    catch (const std::invalid_argument&) {
    }

    // Test 2: Verkeerde embeddingdimensie moet worden afgewezen.
    try {
        Tensor input(
            {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
            {2, 3}
        );

        attention.forward(input);

        throw std::runtime_error(
            "SelfAttention should reject incorrect embedding dimension"
        );
    }
    catch (const std::invalid_argument&) {
    }

    // Test 3: Lege sequence moet worden afgewezen.
    try {
        Tensor input({}, {0, 4});
        attention.forward(input);

        throw std::runtime_error(
            "SelfAttention should reject empty sequences"
        );
    }
    catch (const std::invalid_argument&) {
    }
}


void test_finite_output()
{
    SelfAttention attention(4, 2, 42);

    Tensor input(
        {
            0.1f, 0.2f, 0.3f, 0.4f,
            0.5f, 0.6f, 0.7f, 0.8f,
            0.9f, 1.0f, 1.1f, 1.2f
        },
        {3, 4}
    );

    const Tensor output = attention.forward(input);

    for (float value : output.data()) {
        if (!std::isfinite(value)) {
            throw std::runtime_error(
                "SelfAttention output contains non-finite values"
            );
        }
    }
}

void test_attention_mathematical_correctness()
{
    const std::size_t embedding_dim = 4;
    const std::size_t head_dim = 2;
    const std::size_t sequence_length = 3;
    const unsigned int seed = 42;

    const std::vector<float> input_data = {
        0.1f, 0.2f, 0.3f, 0.4f,
        0.5f, 0.6f, 0.7f, 0.8f,
        0.9f, 1.0f, 1.1f, 1.2f
    };

    Tensor input(input_data, {sequence_length, embedding_dim});

    SelfAttention attention(embedding_dim, head_dim, seed);

    const Tensor actual = attention.forward(input);

    // Reconstruct the same initial weights.
    const std::size_t weight_count = embedding_dim * head_dim;

    std::vector<float> query_weights(weight_count);
    std::vector<float> key_weights(weight_count);
    std::vector<float> value_weights(weight_count);

    std::mt19937 generator(seed);

    const double dimension_sum =
        static_cast<double>(embedding_dim) +
        static_cast<double>(head_dim);

    const float limit = static_cast<float>(
        std::sqrt(6.0 / dimension_sum)
    );

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    for (std::size_t i = 0; i < weight_count; ++i) {
        query_weights[i] = distribution(generator);
        key_weights[i] = distribution(generator);
        value_weights[i] = distribution(generator);
    }

    // Calculate Q, K and V independently.
    std::vector<float> queries(sequence_length * head_dim);
    std::vector<float> keys(sequence_length * head_dim);
    std::vector<float> values(sequence_length * head_dim);

    for (std::size_t token = 0; token < sequence_length; ++token) {
        for (std::size_t feature = 0; feature < head_dim; ++feature) {
            for (std::size_t input_feature = 0;
                 input_feature < embedding_dim;
                 ++input_feature) {

                const float input_value =
                    input_data[token * embedding_dim + input_feature];

                const std::size_t weight_index =
                    input_feature * head_dim + feature;

                const std::size_t output_index =
                    token * head_dim + feature;

                queries[output_index] +=
                    input_value * query_weights[weight_index];

                keys[output_index] +=
                    input_value * key_weights[weight_index];

                values[output_index] +=
                    input_value * value_weights[weight_index];
            }
        }
    }

    // Calculate scaled attention scores.
    std::vector<float> scores(
        sequence_length * sequence_length
    );

    const float scale = std::sqrt(static_cast<float>(head_dim));

    for (std::size_t query = 0; query < sequence_length; ++query) {
        for (std::size_t key = 0; key < sequence_length; ++key) {
            float score = 0.0f;

            for (std::size_t feature = 0; feature < head_dim; ++feature) {
                score +=
                    queries[query * head_dim + feature] *
                    keys[key * head_dim + feature];
            }

            scores[query * sequence_length + key] = score / scale;
        }
    }

    // Apply numerically stable row-wise softmax.
    std::vector<float> attention_weights(scores.size());

    for (std::size_t query = 0; query < sequence_length; ++query) {
        float maximum = -std::numeric_limits<float>::infinity();

        for (std::size_t key = 0; key < sequence_length; ++key) {
            const float score =
                scores[query * sequence_length + key];

            if (score > maximum) {
                maximum = score;
            }
        }

        float denominator = 0.0f;

        for (std::size_t key = 0; key < sequence_length; ++key) {
            const std::size_t index =
                query * sequence_length + key;

            attention_weights[index] =
                std::exp(scores[index] - maximum);

            denominator += attention_weights[index];
        }

        for (std::size_t key = 0; key < sequence_length; ++key) {
            attention_weights[
                query * sequence_length + key
            ] /= denominator;
        }
    }

    // Calculate the expected output.
    std::vector<float> expected(
        sequence_length * head_dim,
        0.0f
    );

    for (std::size_t query = 0; query < sequence_length; ++query) {
        for (std::size_t feature = 0; feature < head_dim; ++feature) {
            for (std::size_t key = 0; key < sequence_length; ++key) {
                expected[query * head_dim + feature] +=
                    attention_weights[
                        query * sequence_length + key
                    ] *
                    values[key * head_dim + feature];
            }
        }
    }

    // Compare actual and expected output.
    const float tolerance = 1e-5f;

    if (actual.data().size() != expected.size()) {
        throw std::runtime_error(
            "SelfAttention output has an incorrect number of values"
        );
    }

    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::abs(actual.data()[i] - expected[i]) > tolerance) {
            throw std::runtime_error(
                "SelfAttention mathematical correctness test failed"
            );
        }
    }
}

void test_non_finite_input()
{
    SelfAttention attention(4, 2, 42);

    const std::vector<float> invalid_values = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()
    };

    for (const float invalid_value : invalid_values) {
        Tensor input(
            {
                0.1f, 0.2f, 0.3f, 0.4f,
                0.5f, invalid_value, 0.7f, 0.8f,
                0.9f, 1.0f, 1.1f, 1.2f
            },
            {3, 4}
        );

        bool exception_thrown = false;

        try {
            attention.forward(input);
        }
        catch (const std::invalid_argument&) {
            exception_thrown = true;
        }

        if (!exception_thrown) {
            throw std::runtime_error(
                "SelfAttention accepted a non-finite input value"
            );
        }
    }
}

int main()
{
    try {
        const std::size_t embedding_dim = 4;
        const std::size_t head_dim = 2;
        const std::size_t sequence_length = 3;

        SelfAttention attention(
            embedding_dim,
            head_dim,
            42
        );

        Tensor input(
            {
                0.1f, 0.2f, 0.3f, 0.4f,
                0.5f, 0.6f, 0.7f, 0.8f,
                0.9f, 1.0f, 1.1f, 1.2f
            },
            {sequence_length, embedding_dim}
        );

        const Tensor output = attention.forward(input);

        const auto& output_shape = output.shape();

        if (output_shape.size() != 2) {
            throw std::runtime_error(
                "Output must be a 2D tensor"
            );
        }

        if (output_shape[0] != sequence_length) {
            throw std::runtime_error(
                "Output sequence length is incorrect"
            );
        }

        if (output_shape[1] != head_dim) {
            throw std::runtime_error(
                "Output head dimension is incorrect"
            );
        }

        test_deterministic_initialization();

        test_invalid_input();

        test_non_finite_input();

        test_finite_output();

        test_attention_mathematical_correctness();

        std::cout << "SelfAttention tests passed.\n";

        return 0;
    }
    catch (const std::exception& exception) {
        std::cerr << "SelfAttention test failed: "
                  << exception.what() << '\n';

        return 1;
    }
    
}
