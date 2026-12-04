//4-12-2026


#include "EarlyStopping.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

void test_first_validation_loss_is_accepted()
{
    EarlyStopping early_stopping;

    assert(early_stopping.update(0.5f));
    assert(early_stopping.has_best_loss());
    assert(early_stopping.best_loss() == 0.5f);
    assert(early_stopping.epochs_without_improvement() == 0);
}

void test_improvement_resets_patience()
{
    EarlyStopping early_stopping({
        .patience = 3,
        .min_delta = 0.0f
    });

    assert(early_stopping.update(0.8f));
    assert(!early_stopping.update(0.9f));
    assert(early_stopping.epochs_without_improvement() == 1);

    assert(early_stopping.update(0.7f));
    assert(early_stopping.epochs_without_improvement() == 0);
}

void test_min_delta()
{
    EarlyStopping early_stopping({
        .patience = 2,
        .min_delta = 0.05f
    });

    assert(early_stopping.update(0.5f));

    // Improvement smaller than min_delta.
    assert(!early_stopping.update(0.48f));
    assert(early_stopping.best_loss() == 0.5f);

    // Improvement larger than min_delta.
    assert(early_stopping.update(0.4f));
    assert(early_stopping.best_loss() == 0.4f);
}

void test_patience_triggers_stopping()
{
    EarlyStopping early_stopping({
        .patience = 2,
        .min_delta = 0.0f
    });

    assert(early_stopping.update(0.5f));
    assert(!early_stopping.should_stop());

    assert(!early_stopping.update(0.6f));
    assert(!early_stopping.should_stop());

    assert(!early_stopping.update(0.7f));
    assert(early_stopping.should_stop());

    assert(early_stopping.epochs_without_improvement() == 2);
}

void test_counter_does_not_exceed_patience()
{
    EarlyStopping early_stopping({
        .patience = 1,
        .min_delta = 0.0f
    });

    assert(early_stopping.update(0.5f));
    assert(!early_stopping.update(0.6f));
    assert(early_stopping.should_stop());

    // Additional updates must not increase the counter.
    assert(!early_stopping.update(0.7f));
    assert(early_stopping.epochs_without_improvement() == 1);
}

void test_first_loss_with_large_min_delta()
{
    EarlyStopping early_stopping({
        .patience = 2,
        .min_delta = std::numeric_limits<float>::max()
    });

    assert(early_stopping.update(0.0f));
    assert(early_stopping.has_best_loss());
}

void test_invalid_configuration()
{
    bool threw = false;

    try {
        EarlyStopping early_stopping({
            .patience = 0,
            .min_delta = 0.0f
        });
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);

    threw = false;

    try {
        EarlyStopping early_stopping({
            .patience = 2,
            .min_delta = -0.1f
        });
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);

    threw = false;

    try {
        EarlyStopping early_stopping({
            .patience = 2,
            .min_delta = std::numeric_limits<float>::infinity()
        });
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);
}

void test_invalid_validation_loss()
{
    EarlyStopping early_stopping;

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();

    bool nan_thrown = false;
    bool infinity_thrown = false;
    bool negative_thrown = false;

    try {
        early_stopping.update(nan);
    }
    catch (const std::invalid_argument&) {
        nan_thrown = true;
    }

    try {
        early_stopping.update(infinity);
    }
    catch (const std::invalid_argument&) {
        infinity_thrown = true;
    }

    try {
        early_stopping.update(-0.1f);
    }
    catch (const std::invalid_argument&) {
        negative_thrown = true;
    }

    assert(nan_thrown);
    assert(infinity_thrown);
    assert(negative_thrown);

    // Invalid values must not modify the state.
    assert(!early_stopping.has_best_loss());
    assert(early_stopping.epochs_without_improvement() == 0);
}

int main()
{
    test_first_validation_loss_is_accepted();
    test_improvement_resets_patience();
    test_min_delta();
    test_patience_triggers_stopping();
    test_counter_does_not_exceed_patience();
    test_first_loss_with_large_min_delta();
    test_invalid_configuration();
    test_invalid_validation_loss();

    std::cout << "All EarlyStopping tests passed.\n";
    return 0;
}
