//1-12-2026


// 1-12-2026

#include "../include/Initializers.h"

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_invalid_dimensions() {
    std::mt19937 generator(42);

    bool fan_in_threw = false;

    try {
        initializers::he_initialize(0, 2, generator);
    }
    catch (const std::invalid_argument&) {
        fan_in_threw = true;
    }

    check(
        fan_in_threw,
        "He initialization accepted a fan_in of zero"
    );

    bool fan_out_threw = false;

    try {
        initializers::he_initialize(3, 0, generator);
    }
    catch (const std::invalid_argument&) {
        fan_out_threw = true;
    }

    check(
        fan_out_threw,
        "He initialization accepted a fan_out of zero"
    );
}

int main() {
    std::mt19937 generator(42);

    auto [weights, biases] =
        initializers::he_initialize(3, 2, generator);

    check(
        weights.shape() == std::vector<std::size_t>{3, 2},
        "He initialization produced an incorrect weight shape"
    );

    check(
        biases.shape() == std::vector<std::size_t>{2},
        "He initialization produced an incorrect bias shape"
    );

    for (float bias : biases.data()) {
        check(
            bias == 0.0f,
            "He initialization did not initialize biases to zero"
        );
    }

    test_invalid_dimensions();

    std::cout << "All Initializer tests passed!\n";

    return 0;
}
