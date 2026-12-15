//14-12-2026


#include "PositionalEncoding.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

void check(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_close(
    float actual,
    float expected,
    const char* message
)
{
    constexpr float tolerance = 1e-5f;

    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message);
    }
}

int main()
{
    // Test 1: Valid constructor.
    //PositionalEncoding encoding(128);

    // Test 2: Zero embedding dimension must be rejected.
    bool zero_dimension_thrown = false;

    try {
        PositionalEncoding invalid_encoding(0);
    }
    catch (const std::invalid_argument&) {
        zero_dimension_thrown = true;
    }

    check(
        zero_dimension_thrown,
        "Zero embedding dimension should throw"
    );

    // Test 3: 2D input with zero values.
    // Position zero should produce [0, 1, 0, 1].
    Tensor input(
        std::vector<float>(12, 0.0f),
        {3, 4}
    );

    // const Tensor output = encoding.forward(
    //     Tensor(
    //         std::vector<float>(12, 0.0f),
    //         {3, 4}
    //     )
    // );

    // The test encoder must have dimension 4.
    PositionalEncoding encoding_4d(4);

    const Tensor result = encoding_4d.forward(input);

    check(
        result.shape() == std::vector<std::size_t>{3, 4},
        "2D output shape is incorrect"
    );

    check_close(
        result.at({0, 0}), 0.0f,
        "Position 0, dimension 0 should be sin(0)"
    );

    check_close(
        result.at({0, 1}), 1.0f,
        "Position 0, dimension 1 should be cos(0)"
    );

    check_close(
        result.at({0, 2}), 0.0f,
        "Position 0, dimension 2 should be sin(0)"
    );

    check_close(
        result.at({0, 3}), 1.0f,
        "Position 0, dimension 3 should be cos(0)"
    );

    // Test 4: Position one should use the sinusoidal formula.
    check_close(
        result.at({1, 0}),
        std::sin(1.0f),
        "Position 1, dimension 0 is incorrect"
    );

    check_close(
        result.at({1, 1}),
        std::cos(1.0f),
        "Position 1, dimension 1 is incorrect"
    );

    check_close(
        result.at({1, 2}),
        std::sin(1.0f / 100.0f),
        "Position 1, dimension 2 is incorrect"
    );

    check_close(
        result.at({1, 3}),
        std::cos(1.0f / 100.0f),
        "Position 1, dimension 3 is incorrect"
    );

    // Test 5: Original input must remain unchanged.
    for (const float value : input.data()) {
        check_close(
            value,
            0.0f,
            "Original input was modified"
        );
    }

    // Test 6: 3D batch input.
    Tensor batch_input(
        std::vector<float>(24, 0.0f),
        {2, 3, 4}
    );

    const Tensor batch_output =
        encoding_4d.forward(batch_input);

    check(
        batch_output.shape() ==
            std::vector<std::size_t>{2, 3, 4},
        "3D batch output shape is incorrect"
    );

    // Both sequences start at position zero.
    check_close(
        batch_output.at({0, 0, 1}),
        1.0f,
        "First batch position zero is incorrect"
    );

    check_close(
        batch_output.at({1, 0, 1}),
        1.0f,
        "Second batch position zero is incorrect"
    );

    // Test 7: Different sequence lengths.
    Tensor short_input(
        std::vector<float>(8, 0.0f),
        {2, 4}
    );

    Tensor long_input(
        std::vector<float>(20, 0.0f),
        {5, 4}
    );

    check(
        encoding_4d.forward(short_input).shape() ==
            std::vector<std::size_t>{2, 4},
        "Short sequence length is incorrect"
    );

    check(
        encoding_4d.forward(long_input).shape() ==
            std::vector<std::size_t>{5, 4},
        "Long sequence length is incorrect"
    );

    // Test 8: Incorrect embedding dimension.
    bool wrong_dimension_thrown = false;

    try {
        Tensor wrong_input(
            std::vector<float>(15, 0.0f),
            {3, 5}
        );

        encoding_4d.forward(wrong_input);
    }
    catch (const std::invalid_argument&) {
        wrong_dimension_thrown = true;
    }

    check(
        wrong_dimension_thrown,
        "Incorrect embedding dimension should throw"
    );

    // Test 9: Unsupported tensor dimensions.
    bool unsupported_shape_thrown = false;

    try {
        Tensor wrong_input(
            std::vector<float>(4, 0.0f),
            {1, 1, 1, 4}
        );

        encoding_4d.forward(wrong_input);
    }
    catch (const std::invalid_argument&) {
        unsupported_shape_thrown = true;
    }

    check(
        unsupported_shape_thrown,
        "4D input should throw"
    );

    return 0;
}
