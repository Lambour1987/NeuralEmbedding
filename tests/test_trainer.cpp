//25-11-26
//25-11-26: Vervangen


//25-11-26

#include "Trainer.h"
#include "Evaluator.h"
#include <limits>

#include <iomanip>
#include <iostream>
#include <vector>

//30-11-26
#include <cassert>
#include <cmath>
#include <cstddef>

//4-12-2026
#include <exception>

// Maakt steeds hetzelfde netwerk met dezelfde beginparameters.
Sequential create_network()
{
    Sequential network;

    // Hidden layer 1: 1 -> 2 ReLU-neuronen
    network.add(
        LinearReLU(
            Tensor(
                {0.5f, -0.5f},
                {1, 2}
            ),
            Tensor({0.0f, 0.0f}, {2})
        )
    );

    // Hidden layer 2: 2 -> 2 ReLU-neuronen
    network.add(
        LinearReLU(
            Tensor(
                {0.5f, 0.0f,
                 0.0f, 0.5f},
                {2, 2}
            ),
            Tensor({0.0f, 0.0f}, {2})
        )
    );

    // Output layer: 2 -> 1 lineaire neuron
    network.add(
        Linear(
            Tensor({1.0f, 1.0f}, {2, 1}),
            Tensor({0.0f}, {1})
        )
    );

    return network;
}


Sequential create_embedding_network()
{
    Sequential network;

    // 2 inputfeatures -> 2 embeddingfeatures
    network.add(
        Linear(
            Tensor(
                {1.0f, 0.0f,
                 0.0f, 1.0f},
                {2, 2}
            ),
            Tensor({0.0f, 0.0f}, {2})
        )
    );

    return network;
}

// Berekent de afstand tussen twee embeddings.
float embedding_distance(
    Sequential network,
    const Tensor& first_input,
    const Tensor& second_input
)
{
    const Tensor first = network.forward(first_input);
    const Tensor second = network.forward(second_input);

    float squared_distance = 0.0f;

    for (std::size_t i = 0; i < first.data().size(); ++i) {
        const float difference =
            first.data()[i] - second.data()[i];

        squared_distance += difference * difference;
    }

    return std::sqrt(squared_distance);
}


void test_training_callback()
{
    Sequential network = create_network();

    const std::vector<Tensor> inputs = {
        Tensor({-2.0f}, {1, 1}),
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 0.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1}),
        Tensor({ 3.0f}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({9.0f}, {1, 1})
    };

    GradientDescent optimizer(0.1f);
    Trainer trainer;

    constexpr std::size_t epochs = 5;

    std::size_t callback_count = 0;

    const std::vector<float> losses =
        trainer.train(
            network,
            optimizer,
            inputs,
            targets,
            epochs,
            [&](std::size_t epoch,
                const Sequential& current_network,
                float loss)
            {
                ++callback_count;

                assert(epoch == callback_count);
                assert(current_network.size() == 3);
                assert(std::isfinite(loss));
                assert(loss >= 0.0f);
            }
        );

        assert(callback_count == epochs);
assert(losses.size() == epochs);

std::cout << "Online training callback test passed!\n";

// ==========================================
// Mini-batch callback test
// ==========================================

Sequential mini_batch_network = create_network();

std::size_t mini_batch_callback_count = 0;

const std::vector<float> mini_batch_losses =
    trainer.train_mini_batch(
        mini_batch_network,
        optimizer,
        inputs,
        targets,
        epochs,
        2,
        [&](std::size_t epoch,
            const Sequential& current_network,
            float loss)
        {
            ++mini_batch_callback_count;

            assert(epoch == mini_batch_callback_count);
            assert(current_network.size() == 3);
            assert(std::isfinite(loss));
            assert(loss >= 0.0f);
        }
    );

    assert(mini_batch_callback_count == epochs);
    assert(mini_batch_losses.size() == epochs);

    std::cout << "Mini-batch callback test passed!\n";
}




// 04-12-2026
// Validation tests for mini-batch training.

void test_mini_batch_validation()
{
    Sequential network = create_network();

    const std::vector<Tensor> training_inputs = {
        Tensor({-2.0f}, {1, 1}),
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 0.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1}),
        Tensor({ 3.0f}, {1, 1})
    };

    const std::vector<Tensor> training_targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({9.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_inputs = {
        Tensor({2.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({16.0f}, {1, 1})
    };

    GradientDescent optimizer(0.1f);
    Trainer trainer;

    constexpr std::size_t epochs = 5;
    constexpr std::size_t batch_size = 2;

    std::size_t callback_count = 0;

    const TrainingHistory history =
        trainer.train_mini_batch_with_validation(
            network,
            optimizer,
            training_inputs,
            training_targets,
            validation_inputs,
            validation_targets,
            epochs,
            batch_size,
            [&](std::size_t epoch,
                const Sequential& current_network,
                float training_loss)
            {
                ++callback_count;

                assert(epoch == callback_count);
                assert(current_network.size() == 3);
                assert(std::isfinite(training_loss));
                assert(training_loss >= 0.0f);
            }
        );

    assert(callback_count == epochs);
    assert(history.size() == epochs);
    assert(history.validation_size() == epochs);

    for (float loss : history.losses()) {
        assert(std::isfinite(loss));
        assert(loss >= 0.0f);
    }

    for (float loss : history.validation_losses()) {
        assert(std::isfinite(loss));
        assert(loss >= 0.0f);
    }

    // Verify that the final validation loss matches
    // an independent evaluation of the trained network.
    Evaluator evaluator;

    const float expected_validation_loss =
        evaluator.evaluate_mse(
            network,
            validation_inputs,
            validation_targets
        );

    assert(
        std::fabs(
            history.validation_losses().back() -
            expected_validation_loss
        ) < 1e-5f
    );

    std::cout << "Mini-batch validation test passed!\n";
}


// 04-12-2026
// Validation must not modify network parameters.


void test_validation_preserves_parameters()
{
    Sequential network = create_network();

    // Onaangeroerde kopie als referentie.
    Sequential reference_network = network;

    const std::vector<Tensor> validation_inputs = {
        Tensor({2.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({16.0f}, {1, 1})
    };

    Evaluator evaluator;

    evaluator.evaluate_mse(
        network,
        validation_inputs,
        validation_targets
    );

    // Vergelijk de voorspellingen van beide netwerken.
    // De evaluatie mag de modelparameters niet veranderen.
    for (const Tensor& input : validation_inputs) {
        Tensor expected =
            reference_network.forward(input);

        Tensor actual =
            network.forward(input);

        assert(expected.shape() == actual.shape());
        assert(expected.data().size() == actual.data().size());

        for (std::size_t i = 0; i < expected.data().size(); ++i) {
            assert(
                std::fabs(expected.data()[i] - actual.data()[i])
                < 1e-6f
            );
        }
    }

    std::cout << "Validation parameter preservation test passed!\n";
}


// 04-12-2026
// Ongeldige validatiedata moet worden afgewezen.

void test_empty_validation_data()
{
    Sequential network = create_network();

    const std::vector<Tensor> training_inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    const std::vector<Tensor> training_targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    const std::vector<Tensor> empty_inputs;
    const std::vector<Tensor> empty_targets;

    GradientDescent optimizer(0.1f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch_with_validation(
            network,
            optimizer,
            training_inputs,
            training_targets,
            empty_inputs,
            empty_targets,
            5,
            2
        );
    }
    catch (const std::exception&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    std::cout << "Empty validation data test passed!\n";
}


// Validatie-inputs en targets moeten evenveel voorbeelden bevatten.

void test_mismatched_validation_data()
{
    Sequential network = create_network();

    const std::vector<Tensor> training_inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    const std::vector<Tensor> training_targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_inputs = {
        Tensor({2.0f}, {1, 1}),
        Tensor({3.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_targets = {
        Tensor({4.0f}, {1, 1})
    };

    GradientDescent optimizer(0.1f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch_with_validation(
            network,
            optimizer,
            training_inputs,
            training_targets,
            validation_inputs,
            validation_targets,
            5,
            2
        );
    }
    catch (const std::exception&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    std::cout << "Mismatched validation data test passed!\n";
}



void assert_network_predictions_equal(
    const Sequential& first,
    const Sequential& second,
    const std::vector<Tensor>& inputs
);

void assert_tensor_vectors_equal(
    const std::vector<Tensor>& actual,
    const std::vector<Tensor>& expected
)
{
    assert(actual.size() == expected.size());

    for (std::size_t i = 0; i < actual.size(); ++i) {
        assert(actual[i].shape() == expected[i].shape());
        assert(actual[i].data() == expected[i].data());
    }
}

void assert_optimizer_metadata_equal(
    const OptimizerNetworkMetadata& actual,
    const OptimizerNetworkMetadata& expected
)
{
    assert(actual.layer_types == expected.layer_types);
    assert(actual.negative_slopes == expected.negative_slopes);
}

void assert_momentum_states_equal(
    const MomentumState& actual,
    const MomentumState& expected
)
{
    assert(actual.initialized == expected.initialized);

    assert_optimizer_metadata_equal(
        actual.network_metadata,
        expected.network_metadata
    );

    assert_tensor_vectors_equal(
        actual.weight_velocity,
        expected.weight_velocity
    );

    assert_tensor_vectors_equal(
        actual.bias_velocity,
        expected.bias_velocity
    );
}

void assert_adam_states_equal(
    const AdamState& actual,
    const AdamState& expected
)
{
    assert(actual.initialized == expected.initialized);
    assert(actual.time_step == expected.time_step);

    assert_optimizer_metadata_equal(
        actual.network_metadata,
        expected.network_metadata
    );

    assert_tensor_vectors_equal(actual.weight_m, expected.weight_m);
    assert_tensor_vectors_equal(actual.weight_v, expected.weight_v);
    assert_tensor_vectors_equal(actual.bias_m, expected.bias_m);
    assert_tensor_vectors_equal(actual.bias_v, expected.bias_v);
}

void test_invalid_dataset_shapes_preserves_parameters()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    // Eerste input heeft bewust rank 1 in plaats van rank 2.
    const std::vector<Tensor> training_inputs = {
        Tensor({1.0f}, {1}),
        Tensor({2.0f}, {1, 1})
    };

    const std::vector<Tensor> training_targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch(
            network,
            optimizer,
            training_inputs,
            training_targets,
            5,
            2
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    // Het netwerk moet ongewijzigd zijn gebleven.
    const std::vector<Tensor> reference_inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    assert_network_predictions_equal(
        network,
        reference_network,
        reference_inputs
    );

    std::cout
        << "Invalid dataset shapes preservation test passed!\n";
}


// Print de voorspellingen na training.
void print_predictions(
    const Sequential& network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
)
{
    std::cout << "\n"
              << std::setw(10) << "Input"
              << std::setw(15) << "Target"
              << std::setw(15) << "Prediction"
              << '\n';

    // forward is niet const, dus we gebruiken hier een kopie.
    Sequential prediction_network = network;

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        Tensor prediction =
            prediction_network.forward(inputs[i]);

        std::cout << std::setw(10)
                  << inputs[i].data()[0]
                  << std::setw(15)
                  << targets[i].data()[0]
                  << std::setw(15)
                  << prediction.data()[0]
                  << '\n';
    }
}

void assert_network_predictions_equal(
    const Sequential& first,
    const Sequential& second,
    const std::vector<Tensor>& inputs
)
{
    Sequential first_copy = first;
    Sequential second_copy = second;

    for (const Tensor& input : inputs) {
        const Tensor first_prediction =
            first_copy.forward(input);

        const Tensor second_prediction =
            second_copy.forward(input);

        assert(first_prediction.shape() == second_prediction.shape());

        assert(
            first_prediction.data().size() ==
            second_prediction.data().size()
        );

        for (std::size_t i = 0;
             i < first_prediction.data().size();
             ++i) {
            assert(
                std::fabs(
                    first_prediction.data()[i] -
                    second_prediction.data()[i]
                ) < 1e-6f
            );
        }
    }
}


// Ongeldige trainingsdata mag het netwerk niet wijzigen.

void test_invalid_training_data_preserves_parameters()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    const std::vector<Tensor> training_inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    // Opzettelijk één target te weinig.
    const std::vector<Tensor> training_targets = {
        Tensor({1.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_inputs = {
        Tensor({2.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_targets = {
        Tensor({4.0f}, {1, 1})
    };

    GradientDescent optimizer(0.1f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch_with_validation(
            network,
            optimizer,
            training_inputs,
            training_targets,
            validation_inputs,
            validation_targets,
            5,
            2
        );
    }
    catch (const std::exception&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    // Controleer of de voorspellingen onveranderd zijn.
    for (const Tensor& input : validation_inputs) {
        Tensor expected = reference_network.forward(input);
        Tensor actual = network.forward(input);

        assert(expected.shape() == actual.shape());

        for (std::size_t i = 0; i < expected.data().size(); ++i) {
            assert(
                std::fabs(expected.data()[i] - actual.data()[i])
                < 1e-6f
            );
        }
    }

    std::cout << "Invalid training data preservation test passed!\n";
}


void test_early_stopping_restores_best_model()
{
    const std::vector<Tensor> training_inputs = {
        Tensor({-2.0f}, {1, 1}),
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 0.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1}),
        Tensor({ 3.0f}, {1, 1})
    };

    const std::vector<Tensor> training_targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({9.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_inputs = {
        Tensor({2.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({16.0f}, {1, 1})
    };

    Sequential network = create_network();
    Sequential reference_network = create_network();

    GradientDescent optimizer(0.01f);
    GradientDescent reference_optimizer(0.01f);

    Trainer trainer;

    // Train het referentienetwerk precies één epoch.
    trainer.train_mini_batch(
        reference_network,
        reference_optimizer,
        training_inputs,
        training_targets,
        1,
        2
    );

    EarlyStoppingConfig config;
    config.patience = 2;
    config.min_delta = std::numeric_limits<float>::max();

    std::size_t callback_count = 0;

    const TrainingHistory history =
        trainer.train_mini_batch_with_early_stopping(
            network,
            optimizer,
            training_inputs,
            training_targets,
            validation_inputs,
            validation_targets,
            10,
            2,
            config,
            [&](std::size_t epoch,
                const Sequential& current_network,
                float training_loss)
            {
                ++callback_count;

                assert(epoch == callback_count);
                assert(current_network.size() == 3);
                assert(std::isfinite(training_loss));
            }
        );

    // Eerste epoch is de beste.
    assert(history.best_epoch().has_value());
    assert(*history.best_epoch() == 1);

    // Twee epochs zonder verbetering na de eerste.
    assert(history.size() == 3);
    assert(history.validation_size() == 3);

    assert(history.stopped_early());

    assert(callback_count == 3);

    // Het uiteindelijke netwerk moet overeenkomen
    // met het netwerk na precies één trainingsepoch.
    assert_network_predictions_equal(
        network,
        reference_network,
        validation_inputs
    );

    std::cout << "Early stopping restore test passed!\n";
}

void test_early_stopping_restores_momentum_state()
{
    const std::vector<Tensor> training_inputs = {
        Tensor({-2.0f}, {1, 1}),
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 0.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1}),
        Tensor({ 3.0f}, {1, 1})
    };

    const std::vector<Tensor> training_targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({9.0f}, {1, 1})
    };

    Sequential network = create_network();
    Sequential reference_network = create_network();

    Momentum optimizer(0.01f, 0.9f);
    Momentum reference_optimizer(0.01f, 0.9f);

    Trainer trainer;

    // Referentie: precies één epoch trainen.
    trainer.train_mini_batch(
        reference_network,
        reference_optimizer,
        training_inputs,
        training_targets,
        1,
        2
    );

    const MomentumState expected_state =
        reference_optimizer.get_state();

    EarlyStoppingConfig config;
    config.patience = 2;
    config.min_delta = std::numeric_limits<float>::max();

    const TrainingHistory history =
        trainer.train_mini_batch_with_early_stopping(
            network,
            optimizer,
            training_inputs,
            training_targets,
            training_inputs,
            training_targets,
            10,
            2,
            config
        );

    assert(history.stopped_early());
    assert(history.best_epoch().has_value());
    assert(*history.best_epoch() == 1);

    assert_network_predictions_equal(
        network,
        reference_network,
        training_inputs
    );

    assert_momentum_states_equal(
        optimizer.get_state(),
        expected_state
    );

    std::cout
        << "Early stopping Momentum state restore test passed!\n";
}

void test_early_stopping_restores_adam_state()
{
    const std::vector<Tensor> training_inputs = {
        Tensor({-2.0f}, {1, 1}),
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 0.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1}),
        Tensor({ 3.0f}, {1, 1})
    };

    const std::vector<Tensor> training_targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({9.0f}, {1, 1})
    };

    Sequential network = create_network();
    Sequential reference_network = create_network();

    Adam optimizer(0.01f);
    Adam reference_optimizer(0.01f);

    Trainer trainer;

    // Referentie: precies één epoch trainen.
    trainer.train_mini_batch(
        reference_network,
        reference_optimizer,
        training_inputs,
        training_targets,
        1,
        2
    );

    const AdamState expected_state =
        reference_optimizer.get_state();

    EarlyStoppingConfig config;
    config.patience = 2;
    config.min_delta = std::numeric_limits<float>::max();

    const TrainingHistory history =
        trainer.train_mini_batch_with_early_stopping(
            network,
            optimizer,
            training_inputs,
            training_targets,
            training_inputs,
            training_targets,
            10,
            2,
            config
        );

    assert(history.stopped_early());
    assert(history.best_epoch().has_value());
    assert(*history.best_epoch() == 1);

    assert_network_predictions_equal(
        network,
        reference_network,
        training_inputs
    );

    assert_adam_states_equal(
        optimizer.get_state(),
        expected_state
    );

    std::cout
        << "Early stopping Adam state restore test passed!\n";
}

void test_early_stopping_completes_all_epochs()
{
    Sequential network = create_network();

    const std::vector<Tensor> inputs = {
        Tensor({-2.0f}, {1, 1}),
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 0.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1}),
        Tensor({ 3.0f}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({9.0f}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    EarlyStoppingConfig config;
    config.patience = 5;
    config.min_delta = std::numeric_limits<float>::max();

    constexpr std::size_t epochs = 3;

    const TrainingHistory history =
        trainer.train_mini_batch_with_early_stopping(
            network,
            optimizer,
            inputs,
            targets,
            inputs,
            targets,
            epochs,
            2,
            config
        );

    assert(history.size() == epochs);
    assert(history.validation_size() == epochs);

    assert(history.best_epoch().has_value());
    assert(*history.best_epoch() == 1);

    assert(!history.stopped_early());

    std::cout << "Early stopping full training test passed!\n";
}


void test_early_stopping_invalid_training_data_preserves_parameters()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    const std::vector<Tensor> training_inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    // Opzettelijk één target te weinig.
    const std::vector<Tensor> training_targets = {
        Tensor({1.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_inputs = {
        Tensor({2.0f}, {1, 1})
    };

    const std::vector<Tensor> validation_targets = {
        Tensor({4.0f}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    EarlyStoppingConfig config;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch_with_early_stopping(
            network,
            optimizer,
            training_inputs,
            training_targets,
            validation_inputs,
            validation_targets,
            5,
            2,
            config
        );
    }
    catch (const std::exception&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        validation_inputs
    );

    std::cout
        << "Early stopping invalid training data test passed!\n";
}


void test_mismatched_dataset_shapes()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    const std::vector<Tensor> training_inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f, 3.0f}, {1, 2})
    };

    const std::vector<Tensor> training_targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch(
            network,
            optimizer,
            training_inputs,
            training_targets,
            5,
            2
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    const std::vector<Tensor> reference_inputs = {
        Tensor({1.0f}, {1, 1})
    };

    assert_network_predictions_equal(
        network,
        reference_network,
        reference_inputs
    );

    std::cout
        << "Mismatched dataset shapes test passed!\n";
}


void test_zero_batch_size_preserves_parameters()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    const std::vector<Tensor> inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch(
            network,
            optimizer,
            inputs,
            targets,
            5,
            0
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        inputs
    );

    std::cout
        << "Zero batch size preservation test passed!\n";
}


void test_invalid_online_dataset_shapes_preserves_parameters()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    const std::vector<Tensor> inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f, 3.0f}, {1, 2})
    };

    const std::vector<Tensor> targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train(
            network,
            optimizer,
            inputs,
            targets,
            1
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        {
            Tensor({1.0f}, {1, 1})
        }
    );

    std::cout
        << "Invalid online dataset shapes preservation test passed!\n";
}

void test_network_input_size_validation()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    // Het netwerk verwacht 1 inputfeature, maar krijgt er 2.
    const std::vector<Tensor> inputs = {
        Tensor({1.0f, 2.0f}, {1, 2}),
        Tensor({2.0f, 3.0f}, {1, 2})
    };

    const std::vector<Tensor> targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({4.0f}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch(
            network, optimizer, inputs, targets, 2, 1
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        {Tensor({1.0f}, {1, 1})}
    );

    std::cout << "Network input size validation test passed!\n";
}


void test_network_output_size_validation()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    const std::vector<Tensor> inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    // Het netwerk produceert 1 outputwaarde, maar krijgt 2 targets.
    const std::vector<Tensor> targets = {
        Tensor({1.0f, 2.0f}, {1, 2}),
        Tensor({4.0f, 5.0f}, {1, 2})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch(
            network, optimizer, inputs, targets, 2, 1
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        {Tensor({1.0f}, {1, 1})}
    );

    std::cout << "Network output size validation test passed!\n";
}


void test_non_finite_later_input_preserves_parameters()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    const float nan_value =
        std::numeric_limits<float>::quiet_NaN();

    const std::vector<Tensor> inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({nan_value}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch(
            network, optimizer, inputs, targets, 2, 1
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        {Tensor({1.0f}, {1, 1})}
    );

    std::cout << "Non-finite later input validation test passed!\n";
}


void test_non_finite_later_target_preserves_parameters()
{
    Sequential network = create_network();
    Sequential reference_network = network;

    const float infinity =
        std::numeric_limits<float>::infinity();

    const std::vector<Tensor> inputs = {
        Tensor({1.0f}, {1, 1}),
        Tensor({2.0f}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({1.0f}, {1, 1}),
        Tensor({infinity}, {1, 1})
    };

    GradientDescent optimizer(0.01f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_mini_batch(
            network, optimizer, inputs, targets, 2, 1
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        {Tensor({1.0f}, {1, 1})}
    );

    std::cout << "Non-finite later target validation test passed!\n";
}


void test_contrastive_similar_pair_moves_closer()
{
    Sequential network = create_embedding_network();

    const Tensor first_input({1.0f, 0.0f}, {1, 2});
    const Tensor second_input({0.0f, 1.0f}, {1, 2});

    const float initial_distance =
        embedding_distance(network, first_input, second_input);

    ContrastivePair pair{
        first_input,
        second_input,
        true
    };

    GradientDescent optimizer(0.05f);
    Trainer trainer;

    const float loss =
        trainer.train_contrastive_step(
            network,
            optimizer,
            pair,
            2.0f
        );

    const float final_distance =
        embedding_distance(network, first_input, second_input);

    assert(std::isfinite(loss));
    assert(loss > 0.0f);
    assert(final_distance < initial_distance);

    std::cout
        << "Contrastive similar pair test passed!\n";
}


void test_contrastive_dissimilar_pair_moves_apart()
{
    Sequential network = create_embedding_network();

    const Tensor first_input({1.0f, 0.0f}, {1, 2});
    const Tensor second_input({0.0f, 1.0f}, {1, 2});

    const float initial_distance =
        embedding_distance(network, first_input, second_input);

    ContrastivePair pair{
        first_input,
        second_input,
        false
    };

    GradientDescent optimizer(0.05f);
    Trainer trainer;

    const float loss =
        trainer.train_contrastive_step(
            network,
            optimizer,
            pair,
            2.0f
        );

    const float final_distance =
        embedding_distance(network, first_input, second_input);

    assert(std::isfinite(loss));
    assert(loss > 0.0f);
    assert(final_distance > initial_distance);

    std::cout
        << "Contrastive dissimilar pair test passed!\n";
}


void test_contrastive_dissimilar_pair_outside_margin()
{
    Sequential network = create_embedding_network();
    Sequential reference_network = network;

    const Tensor first_input({1.0f, 0.0f}, {1, 2});
    const Tensor second_input({0.0f, 1.0f}, {1, 2});

    const float initial_distance =
        embedding_distance(network, first_input, second_input);

    ContrastivePair pair{
        first_input,
        second_input,
        false
    };

    // De beginafstand is sqrt(2), dus groter dan margin 1.
    GradientDescent optimizer(0.05f);
    Trainer trainer;

    const float loss =
        trainer.train_contrastive_step(
            network,
            optimizer,
            pair,
            1.0f
        );

    const float final_distance =
        embedding_distance(network, first_input, second_input);

    assert(loss == 0.0f);

    assert(
        std::fabs(final_distance - initial_distance) < 1e-6f
    );

    assert_network_predictions_equal(
        network,
        reference_network,
        {first_input, second_input}
    );

    std::cout
        << "Contrastive outside margin test passed!\n";
}


void test_contrastive_invalid_input_preserves_parameters()
{
    Sequential network = create_embedding_network();
    Sequential reference_network = network;

    const Tensor valid_input({1.0f, 0.0f}, {1, 2});

    // Verkeerde inputdimensie: het netwerk verwacht 2 features.
    const Tensor invalid_input({1.0f, 2.0f, 3.0f}, {1, 3});

    ContrastivePair pair{
        valid_input,
        invalid_input,
        true
    };

    GradientDescent optimizer(0.05f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_contrastive_step(
            network,
            optimizer,
            pair
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        {valid_input}
    );

    std::cout
        << "Contrastive invalid input preservation test passed!\n";
}


void test_contrastive_invalid_margin_preserves_parameters()
{
    Sequential network = create_embedding_network();
    Sequential reference_network = network;

    const Tensor first_input({1.0f, 0.0f}, {1, 2});
    const Tensor second_input({0.0f, 1.0f}, {1, 2});

    ContrastivePair pair{
        first_input,
        second_input,
        true
    };

    GradientDescent optimizer(0.05f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_contrastive_step(
            network,
            optimizer,
            pair,
            0.0f
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    assert_network_predictions_equal(
        network,
        reference_network,
        {first_input, second_input}
    );

    std::cout
        << "Contrastive invalid margin preservation test passed!\n";
}



void test_contrastive_mini_batch_similar_pairs_moves_closer()
{
    Sequential network = create_embedding_network();

    const Tensor first_input({1.0f, 0.0f}, {1, 2});
    const Tensor second_input({0.0f, 1.0f}, {1, 2});

    const float initial_distance =
        embedding_distance(network, first_input, second_input);

    // Drie paren, zodat ook de kleinere laatste batch wordt getest.
    const std::vector<ContrastivePair> pairs = {
        { first_input, second_input, true },
        { first_input, second_input, true },
        { first_input, second_input, true }
    };

    GradientDescent optimizer(0.05f);
    Trainer trainer;

    const std::vector<float> loss_history =
        trainer.train_contrastive_mini_batch(
            network,
            optimizer,
            pairs,
            1,
            2,
            2.0f
        );

    const float final_distance =
        embedding_distance(network, first_input, second_input);

    assert(loss_history.size() == 1);
    assert(std::isfinite(loss_history[0]));
    assert(loss_history[0] > 0.0f);
    assert(final_distance < initial_distance);

    std::cout
        << "Contrastive mini-batch similar pairs test passed!\n";
}


void test_contrastive_mini_batch_averages_gradients()
{
    Sequential single_network = create_embedding_network();
    Sequential batch_network = create_embedding_network();

    const Tensor first_input({1.0f, 0.0f}, {1, 2});
    const Tensor second_input({0.0f, 1.0f}, {1, 2});

    const ContrastivePair pair{
        first_input,
        second_input,
        true
    };

    // Eén paar in één batch.
    const std::vector<ContrastivePair> single_pair = {
        pair
    };

    // Twee identieke paren in één batch.
    const std::vector<ContrastivePair> duplicate_pairs = {
        pair,
        pair
    };

    GradientDescent single_optimizer(0.05f);
    GradientDescent batch_optimizer(0.05f);

    Trainer trainer;

    trainer.train_contrastive_mini_batch(
        single_network,
        single_optimizer,
        single_pair,
        1,
        1,
        2.0f
    );

    trainer.train_contrastive_mini_batch(
        batch_network,
        batch_optimizer,
        duplicate_pairs,
        1,
        2,
        2.0f
    );

    // Het gemiddelde van twee identieke gradiënten
    // moet dezelfde update opleveren als één gradient.
    assert_network_predictions_equal(
        single_network,
        batch_network,
        { first_input, second_input }
    );

    std::cout
        << "Contrastive mini-batch gradient averaging test passed!\n";
}


void test_contrastive_mini_batch_invalid_later_pair_preserves_parameters()
{
    Sequential network = create_embedding_network();
    Sequential reference_network = network;

    const Tensor valid_input({1.0f, 0.0f}, {1, 2});
    const Tensor second_valid_input({0.0f, 1.0f}, {1, 2});
    const Tensor invalid_input({1.0f, 2.0f, 3.0f}, {1, 3});

    const std::vector<ContrastivePair> pairs = {
        { valid_input, second_valid_input, true },
        { valid_input, second_valid_input, true },
        { valid_input, invalid_input, true }
    };

    GradientDescent optimizer(0.05f);
    Trainer trainer;

    bool exception_thrown = false;

    try {
        trainer.train_contrastive_mini_batch(
            network,
            optimizer,
            pairs,
            1,
            1,
            2.0f
        );
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    // Zelfs het eerste geldige paar mag geen update hebben veroorzaakt.
    assert_network_predictions_equal(
        network,
        reference_network,
        { valid_input, second_valid_input }
    );

    std::cout
        << "Contrastive mini-batch validation test passed!\n";
}


int main()
{
    // Dataset: y = x^2
    const std::vector<Tensor> inputs = {
        Tensor({-2.0f}, {1, 1}),
        Tensor({-1.0f}, {1, 1}),
        Tensor({ 0.0f}, {1, 1}),
        Tensor({ 1.0f}, {1, 1}),
        Tensor({ 3.0f}, {1, 1})
    };

    const std::vector<Tensor> targets = {
        Tensor({4.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1, 1}),
        Tensor({1.0f}, {1, 1}),
        Tensor({9.0f}, {1, 1})
    };

    test_training_callback();
    test_mini_batch_validation();
    test_validation_preserves_parameters();

    test_empty_validation_data();
    test_mismatched_validation_data();
    test_invalid_training_data_preserves_parameters();
    test_invalid_dataset_shapes_preserves_parameters();
    test_mismatched_dataset_shapes();
    test_zero_batch_size_preserves_parameters();
    test_invalid_online_dataset_shapes_preserves_parameters();
    test_network_input_size_validation();
    test_network_output_size_validation();
    test_non_finite_later_input_preserves_parameters();
    test_non_finite_later_target_preserves_parameters();

    test_early_stopping_restores_best_model();
    test_early_stopping_restores_momentum_state();
    test_early_stopping_restores_adam_state();
    test_early_stopping_completes_all_epochs();
    test_early_stopping_invalid_training_data_preserves_parameters();
    test_contrastive_similar_pair_moves_closer();
    test_contrastive_dissimilar_pair_moves_apart();
    test_contrastive_dissimilar_pair_outside_margin();
    test_contrastive_invalid_input_preserves_parameters();
    test_contrastive_invalid_margin_preserves_parameters();
    test_contrastive_mini_batch_similar_pairs_moves_closer();
    test_contrastive_mini_batch_averages_gradients();
    test_contrastive_mini_batch_invalid_later_pair_preserves_parameters();

    // Twee identieke netwerken met dezelfde beginparameters.
    Sequential online_network = create_network();
    Sequential mini_batch_network = create_network();

    // Learning rate blijft 0.1.
    GradientDescent optimizer(0.1f);

    Trainer trainer;

    constexpr std::size_t epochs = 100;
    constexpr std::size_t batch_size = 2;

    std::cout << std::fixed << std::setprecision(4);

    // ==========================================
    // 1. Online gradient descent
    // ==========================================

    std::cout << "\n====================================\n";
    std::cout << "       ONLINE GRADIENT DESCENT\n";
    std::cout << "====================================\n";

    const std::vector<float> online_loss =
        trainer.train(
            online_network,
            optimizer,
            inputs,
            targets,
            epochs
        );

    std::cout << "Initial loss: "
              << online_loss.front() << '\n';

    std::cout << "Final loss:   "
              << online_loss.back() << '\n';

    std::cout << "\nPredictions after online training:\n";

    print_predictions(
        online_network,
        inputs,
        targets
    );

    // ==========================================
    // 2. Mini-batch gradient descent
    // ==========================================

    std::cout << "\n====================================\n";
    std::cout << "       MINI-BATCH GRADIENT DESCENT\n";
    std::cout << "====================================\n";

    std::cout << "Batch size: " << batch_size << '\n';

    const std::vector<float> mini_batch_loss =
        trainer.train_mini_batch(
            mini_batch_network,
            optimizer,
            inputs,
            targets,
            epochs,
            batch_size
        );

    std::cout << "Initial loss: "
              << mini_batch_loss.front() << '\n';

    std::cout << "Final loss:   "
              << mini_batch_loss.back() << '\n';

    std::cout << "\nPredictions after mini-batch training:\n";

    print_predictions(
        mini_batch_network,
        inputs,
        targets
    );

    // ==========================================
    // 3. Vergelijking
    // ==========================================

    std::cout << "\n====================================\n";
    std::cout << "             COMPARISON\n";
    std::cout << "====================================\n";

    std::cout << "Online final loss:      "
              << online_loss.back() << '\n';

    std::cout << "Mini-batch final loss:  "
              << mini_batch_loss.back() << '\n';

    std::cout << "\nTraining comparison completed!\n";

    return 0;
}
