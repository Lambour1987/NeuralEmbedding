//1-12-2026


#include "NetworkFactory.h"

#include "Initializers.h"

#include <random>
#include <utility>

Sequential create_network(unsigned int seed) {
    Sequential network;
    std::mt19937 generator(seed);

    auto [weights1, bias1] =
        initializers::he_initialize(1, 2, generator);

    auto [weights2, bias2] =
        initializers::he_initialize(2, 2, generator);

    network.add(
        LinearReLU(
            std::move(weights1),
            std::move(bias1)
        )
    );

    network.add(
        LinearReLU(
            std::move(weights2),
            std::move(bias2)
        )
    );

    // Outputlaag blijft voorlopig ongewijzigd.
    network.add(
        Linear(
            Tensor({1.0f, 1.0f}, {2, 1}),
            Tensor({0.0f}, {1})
        )
    );

    return network;
}

Sequential create_leaky_network(unsigned int seed) {
    Sequential network;
    std::mt19937 generator(seed);

    auto [weights1, bias1] =
        initializers::he_initialize(1, 2, generator);

    auto [weights2, bias2] =
        initializers::he_initialize(2, 2, generator);

    network.add(
        LinearLeakyReLU(
            std::move(weights1),
            std::move(bias1)
        )
    );

    network.add(
        LinearLeakyReLU(
            std::move(weights2),
            std::move(bias2)
        )
    );

    network.add(
        Linear(
            Tensor({1.0f, 1.0f}, {2, 1}),
            Tensor({0.0f}, {1})
        )
    );

    return network;
}
