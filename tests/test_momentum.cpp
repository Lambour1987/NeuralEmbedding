//30-11-2026


#include "Momentum.h"
#include "Loss.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

namespace {

void require(
    bool condition,
    const std::string& message
) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(
    float actual,
    float expected,
    const std::string& message
) {
    constexpr float tolerance = 0.0001f;

    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(
            message +
            " (expected " + std::to_string(expected) +
            ", got " + std::to_string(actual) + ")"
        );
    }
}

Sequential create_network() {
    Sequential network;

    Tensor weights({1.0f}, {1, 1});
    Tensor bias({0.0f}, {1});

    network.add(Linear(weights, bias));

    return network;
}



void perform_training_step(
    Sequential& network,
    Momentum& optimizer
) {
    Tensor input({1.0f}, {1, 1});
    Tensor target({2.0f}, {1, 1});

    Tensor prediction = network.forward(input);

    Tensor gradients = mean_squared_error_backward(
        prediction,
        target
    );

    network.backward(gradients);
    optimizer.step(network);
}

void test_construction() {
    Momentum optimizer(0.1f);

    require_near(
        optimizer.learning_rate(),
        0.1f,
        "Incorrect learning rate"
    );

    require_near(
        optimizer.momentum(),
        0.9f,
        "Incorrect default momentum"
    );
}


void test_first_update() {
    Sequential network = create_network();

    Momentum optimizer(0.1f, 0.9f);

    Tensor input({1.0f}, {1, 1});
    Tensor target({2.0f}, {1, 1});

    Tensor prediction = network.forward(input);

    Tensor gradients = mean_squared_error_backward(
        prediction,
        target
    );

    network.backward(gradients);

    optimizer.step(network);

    // First velocity = -2.
    // Updated weight = 1.2.
    // Updated bias = 0.2.

    require_near(
        network.weights(0).data()[0],
        1.2f,
        "Incorrect first Momentum weight update"
    );

    require_near(
        network.bias(0).data()[0],
        0.2f,
        "Incorrect first Momentum bias update"
    );
}


void test_second_update_uses_previous_velocity() {
    Sequential network = create_network();

    Momentum optimizer(0.1f, 0.9f);

    Tensor input({1.0f}, {1, 1});
    Tensor target({2.0f}, {1, 1});

    for (int step = 0; step < 2; ++step) {
    Tensor prediction = network.forward(input);

    Tensor gradients = mean_squared_error_backward(
        prediction,
        target
    );

    network.backward(gradients);

    std::cout << "\nStep: " << step + 1 << '\n';
    std::cout << "Prediction: " << prediction.data()[0] << '\n';
    std::cout << "Gradient: " << gradients.data()[0] << '\n';
    std::cout << "Weight gradient: "
              << network.weight_gradients(0).data()[0] << '\n';
    std::cout << "Bias gradient: "
              << network.bias_gradients(0).data()[0] << '\n';

    optimizer.step(network);

    std::cout << "Weight after update: "
              << network.weights(0).data()[0] << '\n';
    std::cout << "Bias after update: "
              << network.bias(0).data()[0] << '\n';
}

    // First update:
    // weight = 1.2, bias = 0.2, velocity = -2.0.
    //
    // Second update:
    // prediction = 1.2 * 1.0 + 0.2 = 1.4
    // gradient = 2 * (1.4 - 2.0) = -1.2
    // velocity = 0.9 * -2.0 + -1.2 = -3.0
    // weight = 1.2 - (0.1 * -3.0) = 1.5
    // bias = 0.2 - (0.1 * -3.0) = 0.5

    require_near(
        network.weights(0).data()[0],
        1.5f,
        "Momentum did not preserve previous weight velocity"
    );

    require_near(
        network.bias(0).data()[0],
        0.5f,
        "Momentum did not preserve previous bias velocity"
    );
}
void test_reset() {
    Sequential network = create_network();
    Momentum optimizer(0.1f, 0.9f);

    // Eerst een succesvolle trainingsstap uitvoeren.
    perform_training_step(network, optimizer);

    require(
        optimizer.get_state().initialized,
        "Momentum must be initialized before reset"
    );

    optimizer.reset();

    const MomentumState reset_state = optimizer.get_state();

    require(
        !reset_state.initialized,
        "Reset must clear Momentum initialized status"
    );

    require(
        reset_state.weight_velocity.empty(),
        "Reset must clear Momentum weight velocities"
    );

    require(
        reset_state.bias_velocity.empty(),
        "Reset must clear Momentum bias velocities"
    );

    require(
        reset_state.network_metadata.layer_types.empty(),
        "Reset must clear Momentum layer metadata"
    );

    require(
        reset_state.network_metadata.negative_slopes.empty(),
        "Reset must clear Momentum negative slopes"
    );

    require_near(
        optimizer.learning_rate(),
        0.1f,
        "Reset unexpectedly changed learning rate"
    );

    require_near(
        optimizer.momentum(),
        0.9f,
        "Reset unexpectedly changed momentum"
    );

    // Na reset moet de optimizer opnieuw kunnen trainen.
    perform_training_step(network, optimizer);

    require(
        optimizer.get_state().initialized,
        "Momentum must initialize again after reset"
    );
}

void test_invalid_parameters() {
    bool invalid_learning_rate = false;
    bool invalid_momentum = false;

    try {
        Momentum optimizer(0.0f);
    }
    catch (const std::invalid_argument&) {
        invalid_learning_rate = true;
    }

    try {
        Momentum optimizer(0.1f, 1.0f);
    }
    catch (const std::invalid_argument&) {
        invalid_momentum = true;
    }

    require(
        invalid_learning_rate,
        "Momentum accepted an invalid learning rate"
    );

    require(
        invalid_momentum,
        "Momentum accepted an invalid momentum factor"
    );
}

void test_get_state() {
    Sequential network = create_network();
    Momentum optimizer(0.1f, 0.9f);

    perform_training_step(network, optimizer);

    MomentumState state = optimizer.get_state();

    require(state.initialized, "Momentum state should be initialized");

    require(
        state.network_metadata.layer_types.size() == 1,
        "Incorrect number of layer types in Momentum state"
    );

    require(
        state.weight_velocity.size() == 1,
        "Incorrect number of weight velocity tensors"
    );

    require(
        state.bias_velocity.size() == 1,
        "Incorrect number of bias velocity tensors"
    );

    require_near(
        state.weight_velocity[0].data()[0],
        -2.0f,
        "Incorrect stored weight velocity"
    );

    require_near(
        state.bias_velocity[0].data()[0],
        -2.0f,
        "Incorrect stored bias velocity"
    );
}
void test_set_state_and_resume() {
    Sequential original_network = create_network();
    Momentum original_optimizer(0.1f, 0.9f);

    perform_training_step(
        original_network,
        original_optimizer
    );

    MomentumState saved_state = original_optimizer.get_state();

    Sequential restored_network = create_network();
    restored_network.set_parameters({
        {
            original_network.layer_type(0),
            original_network.weights(0),
            original_network.bias(0),
            original_network.negative_slope(0)
        }
    });

    Momentum restored_optimizer(0.1f, 0.9f);
    restored_optimizer.set_state(saved_state);

    perform_training_step(
        original_network,
        original_optimizer
    );

    perform_training_step(
        restored_network,
        restored_optimizer
    );

    require_near(
        restored_network.weights(0).data()[0],
        original_network.weights(0).data()[0],
        "Restored Momentum weight update differs from original"
    );

    require_near(
        restored_network.bias(0).data()[0],
        original_network.bias(0).data()[0],
        "Restored Momentum bias update differs from original"
    );
}



void test_overflow_preserves_existing_state() {
    Sequential network = create_network();
    Momentum optimizer(0.1f, 0.9f);

    Tensor input({0.0f}, {1, 1});

    // Eerste succesvolle stap: bouw een bestaande velocity op.
    network.forward(input);
    network.backward(
        Tensor({-2.0e38f}, {1, 1})
    );
    optimizer.step(network);

    const float original_weight =
        network.weights(0).data()[0];

    const float original_bias =
        network.bias(0).data()[0];

    const MomentumState original_state =
        optimizer.get_state();

    require(
        original_state.initialized,
        "Momentum must be initialized before overflow test"
    );

    // De volgende velocityberekening moet overflow veroorzaken.
    network.forward(input);
    network.backward(
        Tensor(
            {-std::numeric_limits<float>::max()},
            {1, 1}
        )
    );

    bool rejected = false;

    try {
        optimizer.step(network);
    }
    catch (const std::overflow_error&) {
        rejected = true;
    }

    require(
        rejected,
        "Momentum must reject a gradient that causes velocity overflow"
    );

    require(
        network.weights(0).data()[0] == original_weight,
        "Failed Momentum step must not modify weights"
    );

    require(
        network.bias(0).data()[0] == original_bias,
        "Failed Momentum step must not modify biases"
    );

    const MomentumState state = optimizer.get_state();

    require(
        state.initialized == original_state.initialized,
        "Failed Momentum step must preserve initialization state"
    );

    require(
        state.weight_velocity[0].data() ==
            original_state.weight_velocity[0].data(),
        "Failed Momentum step must preserve weight velocity"
    );

    require(
        state.bias_velocity[0].data() ==
            original_state.bias_velocity[0].data(),
        "Failed Momentum step must preserve bias velocity"
    );
}
void test_invalid_state() {
    Sequential network = create_network();
    Momentum optimizer(0.1f, 0.9f);

    // Bouw eerst een geldige, bestaande optimizerstatus op.
    perform_training_step(network, optimizer);

    const MomentumState original_state = optimizer.get_state();

    require(
        original_state.initialized,
        "Momentum must be initialized before invalid state tests"
    );

    auto require_original_state_preserved = [&]() {
        const MomentumState current_state = optimizer.get_state();

        require(
            current_state.initialized == original_state.initialized,
            "Invalid set_state changed Momentum initialized status"
        );

        require(
            current_state.network_metadata.layer_types ==
                original_state.network_metadata.layer_types,
            "Invalid set_state changed Momentum layer metadata"
        );

        require(
            current_state.weight_velocity.size() ==
                original_state.weight_velocity.size(),
            "Invalid set_state changed Momentum weight velocity count"
        );

        require(
            current_state.bias_velocity.size() ==
                original_state.bias_velocity.size(),
            "Invalid set_state changed Momentum bias velocity count"
        );

        require_near(
            current_state.weight_velocity[0].data()[0],
            original_state.weight_velocity[0].data()[0],
            "Invalid set_state changed Momentum weight velocity"
        );

        require_near(
            current_state.bias_velocity[0].data()[0],
            original_state.bias_velocity[0].data()[0],
            "Invalid set_state changed Momentum bias velocity"
        );
    };

    MomentumState invalid_state;
    invalid_state.initialized = true;

    invalid_state.network_metadata.layer_types = {
        LayerType::Linear
    };

    invalid_state.network_metadata.negative_slopes = {
        0.0f
    };

    // De velocitytensor ontbreekt.
    bool rejected = false;

    try {
        optimizer.set_state(invalid_state);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Momentum accepted a state with inconsistent layer counts"
    );

    require_original_state_preserved();

    // Een velocity met NaN moet eveneens worden geweigerd.
    invalid_state.weight_velocity.emplace_back(
        std::vector<float>{
            std::numeric_limits<float>::quiet_NaN()
        },
        std::vector<std::size_t>{1, 1}
    );

    invalid_state.bias_velocity.emplace_back(
        std::vector<float>{0.0f},
        std::vector<std::size_t>{1}
    );

    rejected = false;

    try {
        optimizer.set_state(invalid_state);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Momentum accepted a state containing NaN"
    );

    require_original_state_preserved();
}

} // namespace

int main() {
    try {
        test_construction();
        std::cout << "Momentum construction test passed!\n";

        test_first_update();
        std::cout << "Momentum first update test passed!\n";

        test_second_update_uses_previous_velocity();
        std::cout << "Momentum velocity test passed!\n";

        test_reset();
        std::cout << "Momentum reset test passed!\n";

        test_invalid_parameters();
        std::cout << "Momentum validation test passed!\n";

        test_get_state();
        std::cout << "Momentum get state test passed!\n";

        test_set_state_and_resume();
        std::cout << "Momentum set state and resume test passed!\n";

        test_overflow_preserves_existing_state();
        std::cout << "Momentum overflow transaction test passed!\n";

        test_invalid_state();
        std::cout << "Momentum invalid state test passed!\n";

        std::cout << "\nAll Momentum tests passed!\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
