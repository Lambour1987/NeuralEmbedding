//30-11-2026
//4-12-2026

#include "TrainingCheckpoint.h"
#include "ModelSerializer.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cstring>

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

void test_save_and_load() {
    constexpr const char* filename =
        "test_training_checkpoint.nnckpt";

    TrainingCheckpoint checkpoint;

    Sequential original = create_test_network();
    Sequential restored = create_test_network();

    GradientDescent original_optimizer(0.1f);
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


int main() {
    try {
        test_save_and_load();
        test_load_legacy_v2_checkpoint();
        test_missing_file();
        test_wrong_architecture_preserves_state();
        test_corrupted_header();
        test_trailing_data();
        std::cout << "TrainingCheckpoint tests passed!\n";

        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Test failed: "
                  << error.what() << '\n';

        return 1;
    }
}
