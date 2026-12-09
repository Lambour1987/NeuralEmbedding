//2-12-2026


#include "Trainer.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

// Maakt een eenvoudig classificatienetwerk:
// 1 input -> 2 outputklassen.
Sequential create_classification_network()
{
    Sequential network;

    network.add(
        Linear(
            Tensor(
                {0.0f, 0.0f},
                {1, 2}
            ),
            Tensor(
                {0.0f, 0.0f},
                {2}
            )
        )
    );

    return network;
}

void assert_network_parameters_equal(
    const Sequential& network,
    const Tensor& original_weights,
    const Tensor& original_bias
)
{
    const Tensor& weights = network.weights(0);
    const Tensor& bias = network.bias(0);

    assert(weights.data().size() == original_weights.data().size());
    assert(bias.data().size() == original_bias.data().size());

    for (std::size_t i = 0; i < weights.data().size(); ++i) {
        assert(weights.data()[i] == original_weights.data()[i]);
    }

    for (std::size_t i = 0; i < bias.data().size(); ++i) {
        assert(bias.data()[i] == original_bias.data()[i]);
    }
}

// Controleert welke klasse het netwerk voorspelt.
std::size_t predict_class(
    Sequential& network,
    const Tensor& input
)
{
    Tensor logits = network.forward(input);
    Tensor probabilities = softmax(logits);

    const auto& values = probabilities.data();

    return values[0] > values[1] ? 0 : 1;
}

// Test één afzonderlijke classificatietrainingsstap.
void test_classification_step()
{
    Sequential network = create_classification_network();

    GradientDescent optimizer(0.1f);
    Trainer trainer;

    const Tensor input({-1.0f}, {1, 1});
    const Tensor target({1.0f, 0.0f}, {1, 2});

    const float loss =
        trainer.train_classification_step(
            network,
            optimizer,
            input,
            target
        );

    assert(std::isfinite(loss));
    assert(loss > 0.0f);

    std::cout << "Classification step test passed!\n";
}

// Test volledige mini-batchclassificatietraining.
void test_classification_mini_batch()
{
    Sequential network = create_classification_network();

    GradientDescent optimizer(0.1f);
    Trainer trainer;

    // Klasse 0: negatieve input.
    // Klasse 1: positieve input.
    const std::vector<Tensor> inputs = {
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({1.0f, 0.0f}, {1, 2}),
        Tensor({0.0f, 1.0f}, {1, 2})
    };

    constexpr std::size_t epochs = 100;
    constexpr std::size_t batch_size = 2;

    std::size_t callback_count = 0;

    const std::vector<float> losses =
        trainer.train_classification_mini_batch(
            network,
            optimizer,
            inputs,
            targets,
            epochs,
            batch_size,
            [&](std::size_t epoch,
                const Sequential& current_network,
                float loss)
            {
                ++callback_count;

                assert(epoch == callback_count);
                assert(current_network.size() == 1);
                assert(std::isfinite(loss));
                assert(loss >= 0.0f);
            }
        );

    assert(losses.size() == epochs);
    assert(callback_count == epochs);

    // De loss moet tijdens training dalen.
    assert(losses.back() < losses.front());

    // Controleer of beide klassen correct worden herkend.
    assert(predict_class(network, inputs[0]) == 0);
    assert(predict_class(network, inputs[1]) == 1);

    std::cout << "Classification mini-batch test passed!\n";

    std::cout << "Initial classification loss: "
              << losses.front() << '\n';

    std::cout << "Final classification loss:   "
              << losses.back() << '\n';
}

void test_soft_classification_targets()
{
    Sequential network = create_classification_network();
    GradientDescent optimizer(0.1f);
    Trainer trainer;

    const Tensor input({-1.0f}, {1, 1});
    const Tensor target({0.8f, 0.2f}, {1, 2});

    const float loss = trainer.train_classification_step(
        network,
        optimizer,
        input,
        target
    );

    assert(std::isfinite(loss));

    std::cout << "Soft classification target test passed!\n";
}

void test_invalid_classification_target()
{
    Sequential network = create_classification_network();
    GradientDescent optimizer(0.1f);
    Trainer trainer;

    const Tensor input({-1.0f}, {1, 1});
    const Tensor invalid_target({0.8f, 0.8f}, {1, 2});

    const Tensor original_weights = network.weights(0);
    const Tensor original_bias = network.bias(0);

    bool exception_thrown = false;

    try {
        trainer.train_classification_step(
            network,
            optimizer,
            input,
            invalid_target
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_parameters_equal(
        network,
        original_weights,
        original_bias
    );

    std::cout << "Invalid classification target test passed!\n";
}

void test_invalid_later_classification_target_preserves_parameters()
{
    Sequential network = create_classification_network();
    GradientDescent optimizer(0.1f);
    Trainer trainer;

    const std::vector<Tensor> inputs = {
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({1.0f, 0.0f}, {1, 2}),
        Tensor({0.8f, 0.8f}, {1, 2})
    };

    const Tensor original_weights = network.weights(0);
    const Tensor original_bias = network.bias(0);

    bool exception_thrown = false;

    try {
        trainer.train_classification_mini_batch(
            network,
            optimizer,
            inputs,
            targets,
            1,
            1
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_parameters_equal(
        network,
        original_weights,
        original_bias
    );

    std::cout
        << "Invalid later classification target test passed!\n";
}

int main()
{
    test_classification_step();
    test_classification_mini_batch();

    test_soft_classification_targets();
    test_invalid_classification_target();
    test_invalid_later_classification_target_preserves_parameters();

    std::cout << "\nAll classification tests passed!\n";

    return 0;
}