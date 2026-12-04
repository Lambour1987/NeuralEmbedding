//4-12-2026 


#include "TrainingHistory.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

void test_training_history() {
    TrainingHistory history;

    history.append(0.9f);
    history.append(std::vector<float>{0.7f, 0.5f});

    assert(history.size() == 3);
    assert(history.losses().size() == 3);
    assert(history.training_losses().size() == 3);
    assert(history.losses()[0] == 0.9f);
    assert(history.losses()[2] == 0.5f);
}

void test_validation_history() {
    TrainingHistory history;

    history.append_validation(0.8f);
    history.append_validation(std::vector<float>{0.6f, 0.4f});

    assert(history.validation_size() == 3);
    assert(history.validation_losses().size() == 3);
    assert(history.validation_losses()[0] == 0.8f);
    assert(history.validation_losses()[2] == 0.4f);
}

void test_training_and_validation_are_separate() {
    TrainingHistory history;

    history.append(0.5f);
    history.append_validation(0.7f);

    assert(history.size() == 1);
    assert(history.validation_size() == 1);
    assert(history.losses()[0] == 0.5f);
    assert(history.validation_losses()[0] == 0.7f);
}

void test_clear() {
    TrainingHistory history;

    history.append(0.5f);
    history.append_validation(0.7f);

    history.clear();

    assert(history.empty());
    assert(history.validation_empty());
    assert(history.size() == 0);
    assert(history.validation_size() == 0);
}

void test_invalid_training_loss() {
    TrainingHistory history;

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();

    bool nan_thrown = false;
    bool infinity_thrown = false;

    try {
        history.append(nan);
    }
    catch (const std::invalid_argument&) {
        nan_thrown = true;
    }

    try {
        history.append_training(infinity);
    }
    catch (const std::invalid_argument&) {
        infinity_thrown = true;
    }

    assert(nan_thrown);
    assert(infinity_thrown);
    assert(history.empty());
}

void test_invalid_validation_loss() {
    TrainingHistory history;

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();

    bool nan_thrown = false;
    bool infinity_thrown = false;

    try {
        history.append_validation(nan);
    }
    catch (const std::invalid_argument&) {
        nan_thrown = true;
    }

    try {
        history.append_validation(infinity);
    }
    catch (const std::invalid_argument&) {
        infinity_thrown = true;
    }

    assert(nan_thrown);
    assert(infinity_thrown);
    assert(history.validation_empty());
}

void test_set_history() {
    TrainingHistory history;

    history.set_losses({0.9f, 0.6f, 0.3f});
    history.set_validation_losses({0.8f, 0.5f});

    assert(history.size() == 3);
    assert(history.validation_size() == 2);
    assert(history.losses()[1] == 0.6f);
    assert(history.validation_losses()[1] == 0.5f);
}

void test_invalid_set_preserves_existing_history() {
    TrainingHistory history;

    history.set_losses({0.9f, 0.6f});
    history.set_validation_losses({0.8f, 0.5f});

    const float nan = std::numeric_limits<float>::quiet_NaN();

    bool training_thrown = false;
    bool validation_thrown = false;

    try {
        history.set_losses({0.1f, nan});
    }
    catch (const std::invalid_argument&) {
        training_thrown = true;
    }

    try {
        history.set_validation_losses({nan});
    }
    catch (const std::invalid_argument&) {
        validation_thrown = true;
    }

    assert(training_thrown);
    assert(validation_thrown);

    // Existing histories must remain unchanged.
    assert(history.size() == 2);
    assert(history.validation_size() == 2);
    assert(history.losses()[0] == 0.9f);
    assert(history.validation_losses()[0] == 0.8f);
}

void test_early_stopping_metadata()
{
    TrainingHistory history;

    history.set_early_stopping_result(
        0.125f,
        12,
        true
    );

    assert(history.best_validation_loss().has_value());
    assert(history.best_epoch().has_value());

    assert(history.best_validation_loss().value() == 0.125f);
    assert(history.best_epoch().value() == 12);
    assert(history.stopped_early());
}

void test_early_stopping_metadata_defaults()
{
    TrainingHistory history;

    assert(!history.best_validation_loss().has_value());
    assert(!history.best_epoch().has_value());
    assert(!history.stopped_early());
}

void test_invalid_early_stopping_metadata()
{
    TrainingHistory history;

    bool loss_thrown = false;
    bool epoch_thrown = false;

    try {
        history.set_early_stopping_result(
            std::numeric_limits<float>::quiet_NaN(),
            5,
            true
        );
    }
    catch (const std::invalid_argument&) {
        loss_thrown = true;
    }

    try {
        history.set_early_stopping_result(
            0.25f,
            0,
            true
        );
    }
    catch (const std::invalid_argument&) {
        epoch_thrown = true;
    }

    assert(loss_thrown);
    assert(epoch_thrown);

    assert(!history.best_validation_loss().has_value());
    assert(!history.best_epoch().has_value());
}

void test_clear_early_stopping_metadata()
{
    TrainingHistory history;

    history.append(0.5f);
    history.append_validation(0.4f);

    history.set_early_stopping_result(
        0.3f,
        8,
        true
    );

    history.clear();

    assert(history.empty());
    assert(history.validation_empty());

    assert(!history.best_validation_loss().has_value());
    assert(!history.best_epoch().has_value());
    assert(!history.stopped_early());
}

int main() {
    test_training_history();
    test_validation_history();
    test_training_and_validation_are_separate();
    test_clear();
    test_invalid_training_loss();
    test_invalid_validation_loss();
    test_set_history();
    test_invalid_set_preserves_existing_history();
    test_early_stopping_metadata();
    test_early_stopping_metadata_defaults();
    test_invalid_early_stopping_metadata();
    test_clear_early_stopping_metadata();

    std::cout << "All TrainingHistory tests passed.\n";
    return 0;
}
