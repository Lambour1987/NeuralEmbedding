//30-11-2026
//4-12-2026

#include "GradientDescent.h"
#include "TrainingCheckpoint.h"
#include "ModelSerializer.h"
#include "Adam.h"
#include "Momentum.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Function>
void check_throws(Function function, const char* message) {
    bool thrown = false;

    try {
        function();
    }
    catch (const Exception&) {
        thrown = true;
    }

    check(thrown, message);
}

std::vector<char> read_file_bytes(const std::string& filename)
{
    std::ifstream file(filename, std::ios::binary);

    check(
        static_cast<bool>(file),
        "Could not open file for byte comparison"
    );

    return std::vector<char>(
        std::istreambuf_iterator<char>(file),
        std::istreambuf_iterator<char>()
    );
}




void write_file_bytes(
    const std::string& filename,
    const std::vector<char>& bytes)
{
    std::ofstream file(
        filename,
        std::ios::binary | std::ios::trunc
    );

    check(
        static_cast<bool>(file),
        "Could not open file for byte modification"
    );

    file.write(
        bytes.data(),
        static_cast<std::streamsize>(bytes.size())
    );

    check(
        static_cast<bool>(file),
        "Could not write modified checkpoint"
    );
}

template <typename T>
void overwrite_bytes(
    std::vector<char>& bytes,
    std::size_t offset,
    const T& value)
{
    check(
        offset <= bytes.size() &&
        sizeof(T) <= bytes.size() - offset,
        "Invalid checkpoint byte offset"
    );

    std::memcpy(
        bytes.data() + offset,
        &value,
        sizeof(T)
    );
}


Sequential create_test_network() {
    Sequential network;

    network.add(LinearReLU(
        Tensor({1.0f, 2.0f}, {1, 2}),
        Tensor({0.1f, 0.2f}, {2})
    ));

    network.add(LinearLeakyReLU(
        Tensor({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}),
        Tensor({0.3f, 0.4f}, {2}),
        0.01f
    ));

    network.add(Linear(
        Tensor({1.0f, 2.0f}, {2, 1}),
        Tensor({0.5f}, {1})
    ));

    return network;
}

bool tensors_equal(const Tensor& first, const Tensor& second) {
    return first.shape() == second.shape() &&
           first.data() == second.data();
}

bool optimizer_metadata_equal(
    const OptimizerNetworkMetadata& a,
    const OptimizerNetworkMetadata& b)
{
    return a.layer_types == b.layer_types &&
           a.negative_slopes == b.negative_slopes;
}

bool momentum_states_equal(
    const MomentumState& a,
    const MomentumState& b)
{
    if (a.initialized != b.initialized)
        return false;

    if (!a.initialized)
        return true;

    if (!optimizer_metadata_equal(
        a.network_metadata,
        b.network_metadata))
        return false;

    if (a.weight_velocity.size() != b.weight_velocity.size() ||
        a.bias_velocity.size() != b.bias_velocity.size())
        return false;

    for (std::size_t i = 0; i < a.weight_velocity.size(); ++i)
    {
        if (!tensors_equal(
            a.weight_velocity[i],
            b.weight_velocity[i]))
            return false;
    }

    for (std::size_t i = 0; i < a.bias_velocity.size(); ++i)
    {
        if (!tensors_equal(
            a.bias_velocity[i],
            b.bias_velocity[i]))
            return false;
    }

    return true;
}

bool adam_states_equal(
    const AdamState& a,
    const AdamState& b)
{
    if (a.initialized != b.initialized)
        return false;

    if (!a.initialized)
        return true;

    if (a.time_step != b.time_step ||
        !optimizer_metadata_equal(
            a.network_metadata,
            b.network_metadata))
        return false;

    const auto vectors_equal = [](
        const std::vector<Tensor>& first,
        const std::vector<Tensor>& second)
    {
        if (first.size() != second.size())
            return false;

        for (std::size_t i = 0; i < first.size(); ++i)
        {
            if (!tensors_equal(first[i], second[i]))
                return false;
        }

        return true;
    };

    return vectors_equal(a.weight_m, b.weight_m) &&
           vectors_equal(a.weight_v, b.weight_v) &&
           vectors_equal(a.bias_m, b.bias_m) &&
           vectors_equal(a.bias_v, b.bias_v);
}


OptimizerNetworkMetadata create_test_metadata(const Sequential& network)
{
    OptimizerNetworkMetadata metadata;

    for (std::size_t i = 0; i < network.size(); ++i)
    {
        metadata.layer_types.push_back(network.layer_type(i));
        metadata.negative_slopes.push_back(network.negative_slope(i));
    }

    return metadata;
}

std::vector<Tensor> create_test_state_tensors(
    const Sequential& network,
    bool weights,
    float base_value)
{
    std::vector<Tensor> tensors;

    for (std::size_t i = 0; i < network.size(); ++i)
    {
        const Tensor& reference = weights
            ? network.weights(i)
            : network.bias(i);

        std::vector<float> values(
            reference.size(),
            base_value + static_cast<float>(i));

        tensors.emplace_back(
            std::move(values),
            reference.shape()
        );
    }

    return tensors;
}

MomentumState create_test_momentum_state(const Sequential& network)
{
    MomentumState state;
    state.initialized = true;
    state.network_metadata = create_test_metadata(network);
    state.weight_velocity =
        create_test_state_tensors(network, true, 0.11f);
    state.bias_velocity =
        create_test_state_tensors(network, false, 0.22f);

    return state;
}

AdamState create_test_adam_state(const Sequential& network)
{
    AdamState state;
    state.initialized = true;
    state.time_step = 17;
    state.network_metadata = create_test_metadata(network);

    state.weight_m =
        create_test_state_tensors(network, true, 0.11f);
    state.weight_v =
        create_test_state_tensors(network, true, 0.22f);
    state.bias_m =
        create_test_state_tensors(network, false, 0.33f);
    state.bias_v =
        create_test_state_tensors(network, false, 0.44f);

    return state;
}


void test_momentum_checkpoint_roundtrip()
{
    constexpr const char* filename =
        "test_momentum_checkpoint.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential original = create_test_network();
    Sequential restored = create_test_network();

    Momentum original_optimizer(0.04f, 0.83f);
    Momentum restored_optimizer(0.8f, 0.2f);

    const MomentumState expected_state =
        create_test_momentum_state(original);

    original_optimizer.set_state(expected_state);

    TrainingState original_training_state;
    original_training_state.completed_epochs = 15;
    original_training_state.batch_size = 2;
    original_training_state.mode = TrainingMode::MiniBatch;

    checkpoint.save(
        original,
        original_optimizer,
        original_training_state,
        filename
    );

    TrainingState restored_training_state;

    checkpoint.load(
        restored,
        restored_optimizer,
        restored_training_state,
        filename
    );

    check(restored_optimizer.learning_rate() == 0.04f,
          "Momentum learning rate was not restored");

    check(restored_optimizer.momentum() == 0.83f,
          "Momentum coefficient was not restored");

    check(momentum_states_equal(
              expected_state,
              restored_optimizer.get_state()),
          "Momentum internal state was not restored");

    check(restored_training_state.completed_epochs == 15,
          "Momentum checkpoint epoch count was not restored");

    std::remove(filename);
}


void test_adam_checkpoint_roundtrip()
{
    constexpr const char* filename =
        "test_adam_checkpoint.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential original = create_test_network();
    Sequential restored = create_test_network();

    Adam original_optimizer(
        0.003f,
        0.87f,
        0.98f,
        1e-7f,
        0.002f
    );

    Adam restored_optimizer(
        0.5f,
        0.5f,
        0.5f,
        1e-5f,
        0.0f
    );

    const AdamState expected_state =
        create_test_adam_state(original);

    original_optimizer.set_state(expected_state);

    TrainingState original_training_state;
    original_training_state.completed_epochs = 23;
    original_training_state.batch_size = 2;
    original_training_state.mode = TrainingMode::MiniBatch;

    checkpoint.save(
        original,
        original_optimizer,
        original_training_state,
        filename
    );

    TrainingState restored_training_state;

    checkpoint.load(
        restored,
        restored_optimizer,
        restored_training_state,
        filename
    );

    check(restored_optimizer.learning_rate() == 0.003f,
          "Adam learning rate was not restored");

    check(restored_optimizer.beta1() == 0.87f,
          "Adam beta1 was not restored");

    check(restored_optimizer.beta2() == 0.98f,
          "Adam beta2 was not restored");

    check(restored_optimizer.epsilon() == 1e-7f,
          "Adam epsilon was not restored");

    check(restored_optimizer.weight_decay() == 0.002f,
          "Adam weight decay was not restored");

    check(restored_optimizer.time_step() == 17,
          "Adam timestep was not restored");

    check(adam_states_equal(
              expected_state,
              restored_optimizer.get_state()),
          "Adam internal state was not restored");

    check(restored_training_state.completed_epochs == 23,
          "Adam checkpoint epoch count was not restored");

    std::remove(filename);
}


void test_optimizer_type_mismatch_preserves_state()
{
    constexpr const char* filename =
        "test_optimizer_type_mismatch.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential original = create_test_network();
    Sequential restored = create_test_network();

    Adam original_optimizer(
        0.003f,
        0.87f,
        0.98f,
        1e-7f,
        0.002f
    );

    Momentum restored_optimizer(0.08f, 0.75f);

    const AdamState original_optimizer_state =
        create_test_adam_state(original);

    original_optimizer.set_state(original_optimizer_state);

    const MomentumState initial_momentum_state =
        create_test_momentum_state(restored);

    restored_optimizer.set_state(initial_momentum_state);

    TrainingState original_training_state;
    original_training_state.completed_epochs = 23;
    original_training_state.batch_size = 2;
    original_training_state.mode = TrainingMode::MiniBatch;

    TrainingState restored_training_state;
    restored_training_state.completed_epochs = 7;
    restored_training_state.batch_size = 1;
    restored_training_state.mode = TrainingMode::Online;

    TrainingHistory original_history;
    original_history.append({0.9f, 0.6f, 0.3f});
    original_history.append_validation({0.8f, 0.5f});

    TrainingHistory restored_history;
    restored_history.append({9.0f, 8.0f});
    restored_history.append_validation({7.0f});

    const auto original_weights =
        restored.weights(0).data();

    checkpoint.save(
        original,
        original_optimizer,
        original_training_state,
        original_history,
        filename
    );

    check_throws<std::runtime_error>(
        [&]() {
            checkpoint.load(
                restored,
                restored_optimizer,
                restored_training_state,
                restored_history,
                filename
            );
        },
        "Optimizer type mismatch should be rejected"
    );

    check(
        restored.weights(0).data() == original_weights,
        "Network changed after optimizer mismatch"
    );

    check(
        restored_optimizer.learning_rate() == 0.08f,
        "Momentum learning rate changed after optimizer mismatch"
    );

    check(
        restored_optimizer.momentum() == 0.75f,
        "Momentum coefficient changed after optimizer mismatch"
    );

    check(
        momentum_states_equal(
            initial_momentum_state,
            restored_optimizer.get_state()
        ),
        "Momentum state changed after optimizer mismatch"
    );

    check(
        restored_training_state.completed_epochs == 7 &&
        restored_training_state.batch_size == 1 &&
        restored_training_state.mode == TrainingMode::Online,
        "Training state changed after optimizer mismatch"
    );

    check(
        restored_history.losses() ==
            std::vector<float>{9.0f, 8.0f},
        "Training history changed after optimizer mismatch"
    );

    check(
        restored_history.validation_losses() ==
            std::vector<float>{7.0f},
        "Validation history changed after optimizer mismatch"
    );

    std::remove(filename);
}



void test_save_and_load() {
    constexpr const char* filename =
        "test_training_checkpoint.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential original = create_test_network();
    Sequential restored = create_test_network();

    GradientDescent original_optimizer(0.1f, 0.004f, 0.006f);

    GradientDescent restored_optimizer(0.9f);

    TrainingState original_state;
    original_state.completed_epochs = 42;
    original_state.batch_size = 2;
    original_state.mode = TrainingMode::MiniBatch;

    TrainingHistory original_history;

    original_history.append({
        12.5f,
        8.2f,
        4.7f,
        2.1f,
        0.8f
    });

    original_history.append_validation({
        13.0f,
        8.7f,
        5.1f,
        2.4f,
        1.0f
    });

    original_history.set_early_stopping_result(
    0.42f,
    4,
    true
    );

    TrainingState restored_state;
    restored_state.completed_epochs = 5;
    restored_state.batch_size = 1;
    restored_state.mode = TrainingMode::Online;

    Tensor input({2.0f}, {1, 1});
    const Tensor expected = original.forward(input);

    checkpoint.save(
    original,
    original_optimizer,
    original_state,
    original_history,
    filename
    );

    // Verander de parameters van het netwerk dat we gaan herstellen.
    auto changed_parameters = std::vector<LayerParameters>{
        {
            LayerType::ReLU,
            Tensor({10.0f, 20.0f}, {1, 2}),
            Tensor({10.0f, 20.0f}, {2}),
            0.0f
        },
        {
            LayerType::LeakyReLU,
            Tensor({10.0f, 20.0f, 30.0f, 40.0f}, {2, 2}),
            Tensor({10.0f, 20.0f}, {2}),
            0.01f
        },
        {
            LayerType::Linear,
            Tensor({50.0f, 60.0f}, {2, 1}),
            Tensor({50.0f}, {1}),
            0.0f
        }
    };

    restored.set_parameters(changed_parameters);

    TrainingHistory restored_history;

    checkpoint.load(
        restored,
        restored_optimizer,
        restored_state,
        restored_history,
        filename
    );

    const Tensor actual = restored.forward(input);

    check(
        tensors_equal(expected, actual),
        "Predictions differ after loading training checkpoint"
    );

    for (std::size_t i = 0; i < original.size(); ++i) {
        check(
            tensors_equal(original.weights(i), restored.weights(i)),
            "Weights differ after loading training checkpoint"
        );

        check(
            tensors_equal(original.bias(i), restored.bias(i)),
            "Bias differs after loading training checkpoint"
        );
    }

    check(
        restored_optimizer.learning_rate() == 0.1f,
        "Learning rate was not restored"
    );

    check(restored_optimizer.l2_lambda() == 0.004f,
      "GradientDescent L2 lambda was not restored");

    check(restored_optimizer.l1_lambda() == 0.006f,
        "GradientDescent L1 lambda was not restored");

    check(
        restored_state.completed_epochs == 42,
        "Completed epoch count was not restored"
    );

    check(
        restored_state.batch_size == 2,
        "Batch size was not restored"
    );

    check(
        restored_state.mode == TrainingMode::MiniBatch,
        "Training mode was not restored"
    );
    check(
    restored_history.size() == original_history.size(),
    "Training history size was not restored"
    );

    check(
        restored_history.losses() == original_history.losses(),
        "Training history values were not restored"
    );
    check(
    restored_history.validation_size() ==
        original_history.validation_size(),
    "Validation history size was not restored"
    );

    check(
        restored_history.validation_losses() ==
            original_history.validation_losses(),
        "Validation history values were not restored"
    );

    check(
    restored_history.best_validation_loss() ==
        std::optional<float>{0.42f},
    "Best validation loss was not restored"
    );

    check(
        restored_history.best_epoch() ==
            std::optional<std::size_t>{4},
        "Best epoch was not restored"
    );

    check(
        restored_history.stopped_early(),
        "Early stopping result was not restored"
    );

    std::remove(filename);
}

void test_atomic_checkpoint_replacement()
{
    constexpr const char* filename =
        "test_atomic_checkpoint_replacement.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential first_network = create_test_network();
    Sequential second_network = create_test_network();
    Sequential restored_network = create_test_network();

    // Geef het tweede netwerk bewust andere parameters.
    auto changed_parameters = std::vector<LayerParameters>{
        {
            LayerType::ReLU,
            Tensor({10.0f, 20.0f}, {1, 2}),
            Tensor({10.0f, 20.0f}, {2}),
            0.0f
        },
        {
            LayerType::LeakyReLU,
            Tensor({10.0f, 20.0f, 30.0f, 40.0f}, {2, 2}),
            Tensor({10.0f, 20.0f}, {2}),
            0.01f
        },
        {
            LayerType::Linear,
            Tensor({50.0f, 60.0f}, {2, 1}),
            Tensor({50.0f}, {1}),
            0.0f
        }
    };

    second_network.set_parameters(changed_parameters);

    GradientDescent optimizer(0.1f);

    TrainingState state;
    state.completed_epochs = 5;

    // Eerste opslag.
    checkpoint.save(
        first_network,
        optimizer,
        state,
        filename
    );

    // Tweede opslag naar exact hetzelfde bestand.
    state.completed_epochs = 10;

    checkpoint.save(
        second_network,
        optimizer,
        state,
        filename
    );

    GradientDescent restored_optimizer(0.9f);
    TrainingState restored_state;

    checkpoint.load(
        restored_network,
        restored_optimizer,
        restored_state,
        filename
    );

    check(
        restored_state.completed_epochs == 10,
        "Replacement did not preserve the newest training state"
    );

    for (std::size_t i = 0; i < second_network.size(); ++i)
    {
        check(
            tensors_equal(
                second_network.weights(i),
                restored_network.weights(i)
            ),
            "Replacement did not preserve the newest network weights"
        );

        check(
            tensors_equal(
                second_network.bias(i),
                restored_network.bias(i)
            ),
            "Replacement did not preserve the newest network biases"
        );
    }

    std::remove(filename);
}

void test_missing_file() {
    TrainingCheckpoint checkpoint;

    Sequential network = create_test_network();
    GradientDescent optimizer(0.1f);
    TrainingState state;

    check_throws<std::runtime_error>(
        [&]() {
            checkpoint.load(
                network,
                optimizer,
                state,
                "this_training_checkpoint_does_not_exist.nnckpt"
            );
        },
        "Missing training checkpoint should be rejected"
    );
}

void test_invalid_save_preserves_existing_checkpoint()
{
    constexpr const char* filename =
        "test_failed_save_preserves_existing.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential network = create_test_network();
    GradientDescent optimizer(0.1f);

    TrainingState state;
    state.completed_epochs = 12;

    // Eerst een geldig checkpoint opslaan.
    checkpoint.save(
        network,
        optimizer,
        state,
        filename
    );

    const std::vector<char> original_bytes =
        read_file_bytes(filename);

    TrainingHistory invalid_history;

    TrainingState invalid_state = state;
    invalid_state.mode = TrainingMode::MiniBatch;
    invalid_state.batch_size = 0;

    check_throws<std::invalid_argument>(
        [&]() {
            checkpoint.save(
                network,
                optimizer,
                invalid_state,
                invalid_history,
                filename
            );
        },
        "Invalid training state should reject checkpoint save"
    );

    const std::vector<char> resulting_bytes =
        read_file_bytes(filename);

    check(
        resulting_bytes == original_bytes,
        "Existing checkpoint was changed after failed save"
    );

    // Controleer ook dat het oorspronkelijke checkpoint
    // nog steeds normaal geladen kan worden.
    Sequential restored_network = create_test_network();
    GradientDescent restored_optimizer(0.9f);
    TrainingState restored_state;

    checkpoint.load(
        restored_network,
        restored_optimizer,
        restored_state,
        filename
    );

    check(
        restored_state.completed_epochs == 12,
        "Original checkpoint could not be restored after failed save"
    );

    std::remove(filename);
}

void test_wrong_architecture_preserves_state() {
    constexpr const char* filename =
        "test_training_checkpoint_architecture.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential original = create_test_network();
    Sequential incompatible;

    incompatible.add(Linear(
        Tensor({1.0f}, {1, 1}),
        Tensor({0.0f}, {1})
    ));

    GradientDescent original_optimizer(0.1f);
    GradientDescent incompatible_optimizer(0.9f);

    TrainingState original_state;
    original_state.completed_epochs = 42;
    original_state.batch_size = 2;
    original_state.mode = TrainingMode::MiniBatch;

    TrainingState incompatible_state;
    incompatible_state.completed_epochs = 7;
    incompatible_state.batch_size = 1;
    incompatible_state.mode = TrainingMode::Online;

    checkpoint.save(
        original,
        original_optimizer,
        original_state,
        filename
    );

    const auto original_weights =
        incompatible.weights(0).data();

    check_throws<std::invalid_argument>(
        [&]() {
            checkpoint.load(
                incompatible,
                incompatible_optimizer,
                incompatible_state,
                filename
            );
        },
        "Incompatible architecture should be rejected"
    );

    check(
        incompatible.weights(0).data() == original_weights,
        "Network changed after incompatible checkpoint was rejected"
    );

    check(
        incompatible_optimizer.learning_rate() == 0.9f,
        "Optimizer changed after incompatible checkpoint was rejected"
    );

    check(
        incompatible_state.completed_epochs == 7 &&
        incompatible_state.batch_size == 1 &&
        incompatible_state.mode == TrainingMode::Online,
        "Training state changed after incompatible checkpoint was rejected"
    );

    std::remove(filename);
}

void test_corrupted_header() {
    constexpr const char* filename =
        "test_training_checkpoint_corrupt.nnckpt";

    {
        std::ofstream file(filename, std::ios::binary);

        check(
            static_cast<bool>(file),
            "Could not create corrupted test file"
        );

        file.write("INVALID!", 8);

        check(
            static_cast<bool>(file),
            "Could not write corrupted test header"
        );
    }

    TrainingCheckpoint checkpoint;

    Sequential network = create_test_network();
    GradientDescent optimizer(0.1f);
    TrainingState state;

    check_throws<std::runtime_error>(
        [&]() {
            checkpoint.load(
                network,
                optimizer,
                state,
                filename
            );
        },
        "Corrupted checkpoint header should be rejected"
    );

    std::remove(filename);
}

void test_trailing_data() {
    constexpr const char* filename =
        "test_training_checkpoint_trailing.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential original = create_test_network();
    GradientDescent optimizer(0.1f);

    TrainingState state;
    state.completed_epochs = 10;
    state.batch_size = 1;
    state.mode = TrainingMode::Online;

    checkpoint.save(
        original,
        optimizer,
        state,
        filename
    );

    // Voeg bewust een extra byte toe aan het checkpoint.
    {
        std::ofstream file(
            filename,
            std::ios::binary | std::ios::app
        );

        check(
            static_cast<bool>(file),
            "Could not open checkpoint to append trailing data"
        );

        file.put('X');

        check(
            static_cast<bool>(file),
            "Could not append trailing data"
        );
    }

    Sequential restored = create_test_network();
    GradientDescent restored_optimizer(0.9f);

    TrainingState restored_state;
    restored_state.completed_epochs = 3;
    restored_state.batch_size = 1;
    restored_state.mode = TrainingMode::Online;

    const auto original_weights =
        restored.weights(0).data();

    check_throws<std::runtime_error>(
        [&]() {
            checkpoint.load(
                restored,
                restored_optimizer,
                restored_state,
                filename
            );
        },
        "Trailing checkpoint data should be rejected"
    );

    check(
        restored.weights(0).data() == original_weights,
        "Network changed after trailing data was rejected"
    );

    check(
        restored_optimizer.learning_rate() == 0.9f,
        "Optimizer changed after trailing data was rejected"
    );

    check(
        restored_state.completed_epochs == 3,
        "Training state changed after trailing data was rejected"
    );

    std::remove(filename);
}


template <typename T>
void write_legacy_value(std::ostream& stream, const T& value) {
    stream.write(
        reinterpret_cast<const char*>(&value),
        static_cast<std::streamsize>(sizeof(T))
    );

    check(
        static_cast<bool>(stream),
        "Could not write legacy checkpoint value"
    );
}

void create_legacy_v2_checkpoint(
    const Sequential& network,
    const std::string& filename
) {
    std::ofstream file(
        filename,
        std::ios::binary | std::ios::trunc
    );

    check(
        static_cast<bool>(file),
        "Could not create legacy checkpoint"
    );

    const char magic[8] = {
        'N', 'N', 'T', 'C', 'K', 'P', 'T', '1'
    };

    file.write(magic, sizeof(magic));

    write_legacy_value(
        file,
        static_cast<std::uint32_t>(2)
    );

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(12)
    );

    write_legacy_value(file, 0.25f);

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(1)
    );

    write_legacy_value(
        file,
        static_cast<std::uint8_t>(TrainingMode::Online)
    );

    const std::vector<float> old_losses = {
        0.9f,
        0.6f,
        0.3f
    };

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(old_losses.size())
    );

    for (float loss : old_losses) {
        write_legacy_value(file, loss);
    }

    ModelSerializer serializer;
    serializer.save(network, file);

    file.flush();

    check(
        static_cast<bool>(file),
        "Could not finish legacy checkpoint"
    );
}

void test_load_legacy_v2_checkpoint() {
    constexpr const char* filename =
        "test_training_checkpoint_v2.nnckpt";

    Sequential original = create_test_network();
    Sequential restored = create_test_network();

    create_legacy_v2_checkpoint(original, filename);

    TrainingCheckpoint checkpoint;

    GradientDescent optimizer(0.9f);

    TrainingState state;

    TrainingHistory history;
    history.append(99.0f);
    history.append_validation(88.0f);

    checkpoint.load(
        restored,
        optimizer,
        state,
        history,
        filename
    );

    check(
        optimizer.learning_rate() == 0.25f,
        "Legacy learning rate was not restored"
    );

    check(
        state.completed_epochs == 12,
        "Legacy epoch count was not restored"
    );

    check(
        state.batch_size == 1,
        "Legacy batch size was not restored"
    );

    check(
        state.mode == TrainingMode::Online,
        "Legacy training mode was not restored"
    );

    check(
        history.losses() ==
            std::vector<float>{0.9f, 0.6f, 0.3f},
        "Legacy training losses were not restored"
    );

    check(
        history.validation_empty(),
        "Legacy checkpoint should have empty validation history"
    );

    std::remove(filename);
}


void test_legacy_checkpoint_resets_optimizer_state() {
    constexpr const char* filename =
        "test_training_checkpoint_v2_optimizer.nnckpt";

    Sequential original = create_test_network();
    Sequential restored_momentum = create_test_network();
    Sequential restored_adam = create_test_network();

    create_legacy_v2_checkpoint(original, filename);

    TrainingCheckpoint checkpoint;

    TrainingState momentum_training_state;
    TrainingHistory momentum_history;

    // Momentum vooraf initialiseren met bestaande state.
    Momentum momentum_optimizer(0.7f, 0.8f);
    momentum_optimizer.set_state(
        create_test_momentum_state(restored_momentum)
    );

    checkpoint.load(
        restored_momentum,
        momentum_optimizer,
        momentum_training_state,
        momentum_history,
        filename
    );

    const MomentumState momentum_state =
        momentum_optimizer.get_state();

    check(
        !momentum_state.initialized &&
        momentum_state.weight_velocity.empty() &&
        momentum_state.bias_velocity.empty(),
        "Legacy checkpoint did not reset Momentum state"
    );

    check(
        momentum_optimizer.learning_rate() == 0.25f,
        "Legacy checkpoint did not restore Momentum learning rate"
    );

    check(
        momentum_optimizer.momentum() == 0.8f,
        "Legacy checkpoint changed Momentum hyperparameter"
    );

    TrainingState adam_training_state;
    TrainingHistory adam_history;

    // Adam vooraf initialiseren met bestaande state.
    Adam adam_optimizer(0.6f, 0.85f, 0.995f, 1e-7f, 0.02f);
    adam_optimizer.set_state(
        create_test_adam_state(restored_adam)
    );

    checkpoint.load(
        restored_adam,
        adam_optimizer,
        adam_training_state,
        adam_history,
        filename
    );
    const AdamState adam_state = adam_optimizer.get_state();

    check(
        !adam_state.initialized &&
        adam_state.weight_m.empty() &&
        adam_state.weight_v.empty() &&
        adam_state.bias_m.empty() &&
        adam_state.bias_v.empty() &&
        adam_state.time_step == 0,
        "Legacy checkpoint did not reset Adam state"
    );

    check(
        adam_optimizer.learning_rate() == 0.25f,
        "Legacy checkpoint did not restore Adam learning rate"
    );

    check(
        adam_optimizer.beta1() == 0.85f &&
        adam_optimizer.beta2() == 0.995f &&
        adam_optimizer.epsilon() == 1e-7f &&
        adam_optimizer.weight_decay() == 0.02f,
        "Legacy checkpoint changed Adam hyperparameters"
    );

    std::remove(filename);
}


void create_legacy_v3_checkpoint(
    const Sequential& network,
    const std::string& filename
) {
    std::ofstream file(
        filename,
        std::ios::binary | std::ios::trunc
    );

    check(
        static_cast<bool>(file),
        "Could not create legacy v3 checkpoint"
    );

    const char magic[8] = {
        'N', 'N', 'T', 'C', 'K', 'P', 'T', '1'
    };

    file.write(magic, sizeof(magic));

    write_legacy_value(
        file,
        static_cast<std::uint32_t>(3)
    );

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(15)
    );

    write_legacy_value(file, 0.15f);

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(2)
    );

    write_legacy_value(
        file,
        static_cast<std::uint8_t>(TrainingMode::MiniBatch)
    );

    const std::vector<float> training_losses = {
        0.9f,
        0.6f,
        0.3f
    };

    const std::vector<float> validation_losses = {
        0.8f,
        0.5f
    };

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(training_losses.size())
    );

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(validation_losses.size())
    );

    for (float loss : training_losses) {
        write_legacy_value(file, loss);
    }

    for (float loss : validation_losses) {
        write_legacy_value(file, loss);
    }

    ModelSerializer serializer;
    serializer.save(network, file);

    file.flush();

    check(
        static_cast<bool>(file),
        "Could not finish legacy v3 checkpoint"
    );
}


void create_legacy_v4_checkpoint(
    const Sequential& network,
    const std::string& filename
) {
    std::ofstream file(
        filename,
        std::ios::binary | std::ios::trunc
    );

    check(
        static_cast<bool>(file),
        "Could not create legacy v4 checkpoint"
    );

    const char magic[8] = {
        'N', 'N', 'T', 'C', 'K', 'P', 'T', '1'
    };

    file.write(magic, sizeof(magic));

    write_legacy_value(
        file,
        static_cast<std::uint32_t>(4)
    );

    // Gemeenschappelijke trainingsstatus.
    write_legacy_value(
        file,
        static_cast<std::uint64_t>(18)
    );

    write_legacy_value(file, 0.12f);

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(3)
    );

    write_legacy_value(
        file,
        static_cast<std::uint8_t>(TrainingMode::MiniBatch)
    );

    // Optimizer payload: GradientDescent.
    // Waarde 0 is de GradientDescent-typewaarde in het checkpointformaat.
    write_legacy_value(
        file,
        static_cast<std::uint8_t>(0)
    );

    write_legacy_value(file, 0.003f); // L2
    write_legacy_value(file, 0.007f); // L1

    const std::vector<float> training_losses = {
        0.9f,
        0.6f,
        0.3f
    };

    const std::vector<float> validation_losses = {
        0.8f,
        0.5f
    };

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(training_losses.size())
    );

    write_legacy_value(
        file,
        static_cast<std::uint64_t>(validation_losses.size())
    );

    for (float loss : training_losses) {
        write_legacy_value(file, loss);
    }

    for (float loss : validation_losses) {
        write_legacy_value(file, loss);
    }

    // Modelpayload moet als laatste komen.
    ModelSerializer serializer;
    serializer.save(network, file);

    file.flush();

    check(
        static_cast<bool>(file),
        "Could not finish legacy v4 checkpoint"
    );
}

void test_load_legacy_v3_checkpoint() {
    constexpr const char* filename =
        "test_training_checkpoint_v3.nnckpt";

    Sequential original = create_test_network();
    Sequential restored = create_test_network();

    create_legacy_v3_checkpoint(original, filename);

    TrainingCheckpoint checkpoint;
    GradientDescent optimizer(0.9f);

    TrainingState state;
    TrainingHistory history;

    history.append(99.0f);
    history.append_validation(88.0f);

    checkpoint.load(
        restored,
        optimizer,
        state,
        history,
        filename
    );

    check(
        optimizer.learning_rate() == 0.15f,
        "Legacy v3 learning rate was not restored"
    );

    check(
        state.completed_epochs == 15,
        "Legacy v3 epoch count was not restored"
    );

    check(
        state.batch_size == 2,
        "Legacy v3 batch size was not restored"
    );

    check(
        state.mode == TrainingMode::MiniBatch,
        "Legacy v3 training mode was not restored"
    );

    check(
        history.losses() ==
            std::vector<float>{0.9f, 0.6f, 0.3f},
        "Legacy v3 training losses were not restored"
    );

    check(
        history.validation_losses() ==
            std::vector<float>{0.8f, 0.5f},
        "Legacy v3 validation losses were not restored"
    );

    std::remove(filename);
}


void test_load_legacy_v4_checkpoint() {
    constexpr const char* filename =
        "test_training_checkpoint_v4.nnckpt";

    Sequential original = create_test_network();
    Sequential restored = create_test_network();

    create_legacy_v4_checkpoint(original, filename);

    TrainingCheckpoint checkpoint;
    GradientDescent optimizer(0.9f);

    TrainingState state;
    TrainingHistory history;

    history.append(99.0f);
    history.append_validation(88.0f);

    checkpoint.load(
        restored,
        optimizer,
        state,
        history,
        filename
    );

    check(
        optimizer.learning_rate() == 0.12f,
        "Legacy v4 learning rate was not restored"
    );

    check(
        optimizer.l2_lambda() == 0.003f,
        "Legacy v4 L2 lambda was not restored"
    );

    check(
        optimizer.l1_lambda() == 0.007f,
        "Legacy v4 L1 lambda was not restored"
    );

    check(
        state.completed_epochs == 18,
        "Legacy v4 epoch count was not restored"
    );

    check(
        state.batch_size == 3,
        "Legacy v4 batch size was not restored"
    );

    check(
        state.mode == TrainingMode::MiniBatch,
        "Legacy v4 training mode was not restored"
    );

    check(
        history.losses() ==
            std::vector<float>{0.9f, 0.6f, 0.3f},
        "Legacy v4 training losses were not restored"
    );

    check(
        history.validation_losses() ==
            std::vector<float>{0.8f, 0.5f},
        "Legacy v4 validation losses were not restored"
    );

    check(
        !history.best_validation_loss().has_value(),
        "Legacy v4 should not contain a best validation loss"
    );

    check(
        !history.best_epoch().has_value(),
        "Legacy v4 should not contain a best epoch"
    );

    check(
        !history.stopped_early(),
        "Legacy v4 should not contain an early stopping result"
    );

    std::remove(filename);
}

void check_corrupted_load_preserves_state(
    const std::string& filename,
    const char* message)
{
    TrainingCheckpoint checkpoint;

    Sequential network = create_test_network();
    GradientDescent optimizer(0.7f, 0.02f, 0.03f);

    TrainingState state;
    state.completed_epochs = 9;
    state.batch_size = 1;
    state.mode = TrainingMode::Online;

    TrainingHistory history;
    history.append({9.0f, 8.0f});
    history.append_validation({7.0f});
    history.set_early_stopping_result(6.5f, 2, false);

    const auto original_weights = network.weights(0).data();
    const auto original_bias = network.bias(0).data();

    const float original_learning_rate =
        optimizer.learning_rate();

    const float original_l2 = optimizer.l2_lambda();
    const float original_l1 = optimizer.l1_lambda();

    const auto original_training_losses = history.losses();
    const auto original_validation_losses =
        history.validation_losses();

    const auto original_best_loss =
        history.best_validation_loss();

    const auto original_best_epoch =
        history.best_epoch();

    const bool original_stopped_early =
        history.stopped_early();

    bool rejected = false;

    try
    {
        checkpoint.load(
            network,
            optimizer,
            state,
            history,
            filename
        );
    }
    catch (const std::exception&)
    {
        rejected = true;
    }

    check(rejected, message);

    check(
        network.weights(0).data() == original_weights,
        "Network weights changed after corrupted checkpoint"
    );

    check(
        network.bias(0).data() == original_bias,
        "Network bias changed after corrupted checkpoint"
    );

    check(
        optimizer.learning_rate() == original_learning_rate &&
        optimizer.l2_lambda() == original_l2 &&
        optimizer.l1_lambda() == original_l1,
        "Optimizer changed after corrupted checkpoint"
    );

    check(
        state.completed_epochs == 9 &&
        state.batch_size == 1 &&
        state.mode == TrainingMode::Online,
        "Training state changed after corrupted checkpoint"
    );

    check(
        history.losses() == original_training_losses &&
        history.validation_losses() == original_validation_losses,
        "Training history changed after corrupted checkpoint"
    );

    check(
        history.best_validation_loss() == original_best_loss &&
        history.best_epoch() == original_best_epoch &&
        history.stopped_early() == original_stopped_early,
        "Early stopping history changed after corrupted checkpoint"
    );
}

void create_corruption_test_checkpoint(
    const std::string& filename)
{
    TrainingCheckpoint checkpoint;

    Sequential network = create_test_network();
    GradientDescent optimizer(0.12f, 0.003f, 0.007f);

    TrainingState state;
    state.completed_epochs = 18;
    state.batch_size = 3;
    state.mode = TrainingMode::MiniBatch;

    TrainingHistory history;

    checkpoint.save(
        network,
        optimizer,
        state,
        history,
        filename
    );
}

void test_corrupted_optimizer_state()
{
    constexpr const char* filename =
        "test_corrupted_optimizer.nnckpt";

    create_corruption_test_checkpoint(filename);

    auto bytes = read_file_bytes(filename);

    // L2 staat op bytepositie 34.
    const float invalid_l2 =
        std::numeric_limits<float>::quiet_NaN();

    overwrite_bytes(bytes, 34, invalid_l2);

    write_file_bytes(filename, bytes);

    check_corrupted_load_preserves_state(
        filename,
        "Corrupted optimizer state should be rejected"
    );

    std::remove(filename);
}


void test_corrupted_early_stopping_flag()
{
    constexpr const char* filename =
        "test_corrupted_early_stopping.nnckpt";

    create_corruption_test_checkpoint(filename);

    auto bytes = read_file_bytes(filename);

    // De early-stopping aanwezigheidsvlag staat op bytepositie 58.
    const std::uint8_t invalid_flag = 2;

    overwrite_bytes(bytes, 58, invalid_flag);

    write_file_bytes(filename, bytes);

    check_corrupted_load_preserves_state(
        filename,
        "Invalid early stopping flag should be rejected"
    );

    std::remove(filename);
}


void test_truncated_checkpoint()
{
    constexpr const char* filename =
        "test_truncated_checkpoint.nnckpt";

    create_corruption_test_checkpoint(filename);

    auto bytes = read_file_bytes(filename);

    check(
        bytes.size() > 1,
        "Checkpoint is unexpectedly empty"
    );

    // Verwijder de laatste byte.
    bytes.pop_back();

    write_file_bytes(filename, bytes);

    check_corrupted_load_preserves_state(
        filename,
        "Truncated checkpoint should be rejected"
    );

    std::remove(filename);
}

int main() {
    try {
        test_save_and_load();
        test_load_legacy_v2_checkpoint();
        test_legacy_checkpoint_resets_optimizer_state();
        test_load_legacy_v3_checkpoint();

        test_missing_file();
        test_wrong_architecture_preserves_state();
        test_optimizer_type_mismatch_preserves_state();

        test_corrupted_header();
        test_trailing_data();

        test_corrupted_optimizer_state();
        test_corrupted_early_stopping_flag();
        test_truncated_checkpoint();

        test_momentum_checkpoint_roundtrip();
        test_adam_checkpoint_roundtrip();

        test_atomic_checkpoint_replacement();
        test_invalid_save_preserves_existing_checkpoint();

        test_load_legacy_v3_checkpoint();
        test_load_legacy_v4_checkpoint();

        std::cout << "TrainingCheckpoint tests passed!\n";

        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Test failed: "
                  << error.what() << '\n';

        return 1;
    }
}