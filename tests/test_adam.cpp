//30-11-2026


#include "Adam.h"
#include "Loss.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <limits>

#include <cstddef>
#include <vector>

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
    float tolerance,
    const std::string& message
) {
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(
            message +
            " | expected: " + std::to_string(expected) +
            " | actual: " + std::to_string(actual)
        );
    }
}

Sequential create_network() {
    Sequential network;

    network.add(
        Linear(
            Tensor({1.0f}, {1, 1}),
            Tensor({0.0f}, {1})
        )
    );

    return network;
}

// Test 1: standaardinstellingen.
void test_default_values() {
    Adam adam;

    require_near(
        adam.learning_rate(), 0.001f, 1e-8f,
        "Incorrect default learning rate"
    );

    require_near(
        adam.beta1(), 0.9f, 1e-6f,
        "Incorrect default beta1"
    );

    require_near(
        adam.beta2(), 0.999f, 1e-6f,
        "Incorrect default beta2"
    );

    require_near(
        adam.epsilon(), 1e-8f, 1e-12f,
        "Incorrect default epsilon"
    );

    require(
        adam.time_step() == 0,
        "Initial time step must be zero"
    );
    require_near(
    adam.weight_decay(), 0.0f, 1e-8f,
    "Incorrect default weight decay"
);
}

// Test 2: eerste Adam-update.
void test_first_update() {
    Sequential network = create_network();
    Adam adam(0.1f);

    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    Tensor prediction = network.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    // Bij de eerste stap is de bias-correctie exact 1.
    // Beide gradients zijn 4.
    // De parameterupdate is ongeveer 0.1.
    require_near(
        network.weights(0).data()[0],
        0.9f,
        1e-5f,
        "Incorrect first weight update"
    );

    require_near(
        network.bias(0).data()[0],
        -0.1f,
        1e-5f,
        "Incorrect first bias update"
    );

    require(
        adam.time_step() == 1,
        "Time step must be one after first update"
    );
}

// Test 3: tweede update gebruikt de eerdere momenten.
void test_second_update() {
    Sequential network = create_network();
    Adam adam(0.1f);

    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    for (int i = 0; i < 2; ++i) {
        Tensor prediction = network.forward(input);

        Tensor gradients =
            mean_squared_error_backward(prediction, target);

        network.backward(gradients);
        adam.step(network);
    }

    require(
        adam.time_step() == 2,
        "Time step must be two after second update"
    );

    require(
        network.weights(0).data()[0] < 0.9f,
        "Second update should continue reducing the weight"
    );

    require(
        network.bias(0).data()[0] < -0.1f,
        "Second update should continue reducing the bias"
    );
}




// Test 4: reset wist de interne Adam-toestand.
void test_reset() {
    Sequential network = create_network();
    Adam adam(0.1f);

    // Eerst een succesvolle trainingsstap uitvoeren.
    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    Tensor prediction = network.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    require(
        adam.get_state().initialized,
        "Adam must be initialized before reset"
    );

    adam.reset();

    const AdamState reset_state = adam.get_state();

    require(
        !reset_state.initialized,
        "Reset must clear Adam initialized status"
    );

    require(
        reset_state.time_step == 0,
        "Reset must clear Adam time step"
    );

    require(
        reset_state.weight_m.empty() &&
        reset_state.weight_v.empty(),
        "Reset must clear Adam weight moments"
    );

    require(
        reset_state.bias_m.empty() &&
        reset_state.bias_v.empty(),
        "Reset must clear Adam bias moments"
    );

    require(
        reset_state.network_metadata.layer_types.empty() &&
        reset_state.network_metadata.negative_slopes.empty(),
        "Reset must clear Adam network metadata"
    );

    // Hyperparameters moeten behouden blijven.
    require_near(
        adam.learning_rate(), 0.1f, 1e-6f,
        "Reset must preserve the learning rate"
    );

    require_near(
        adam.beta1(), 0.9f, 1e-6f,
        "Reset must preserve beta1"
    );

    require_near(
        adam.beta2(), 0.999f, 1e-6f,
        "Reset must preserve beta2"
    );

    require_near(
        adam.epsilon(), 1e-8f, 1e-12f,
        "Reset must preserve epsilon"
    );

    // Na reset moet Adam opnieuw kunnen trainen.
    prediction = network.forward(input);
    gradients = mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    require(
        adam.get_state().initialized,
        "Adam must initialize again after reset"
    );

    require(
        adam.time_step() == 1,
        "Adam time step must restart at one after reset"
    );
}

// Test 5: ongeldige hyperparameters worden geweigerd.
void test_invalid_parameters() {
    bool rejected = false;

    try {
        Adam adam(0.0f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Adam must reject a zero learning rate");

    rejected = false;

    try {
        Adam adam(0.001f, 1.0f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Adam must reject beta1 equal to one");

    rejected = false;

    try {
        Adam adam(0.001f, 0.9f, -0.1f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Adam must reject a negative beta2");

    rejected = false;

    try {
        Adam adam(0.001f, 0.9f, 0.999f, 0.0f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Adam must reject zero epsilon");
}

void test_weight_decay() {
    Sequential network;

    network.add(
        Linear(
            Tensor({2.0f}, {1, 1}),
            Tensor({3.0f}, {1})
        )
    );

    Adam adam(0.1f, 0.9f, 0.999f, 1e-8f, 0.1f);

    Tensor input({1.0f}, {1, 1});

    network.forward(input);

    // Nulgradient: Adam zelf verandert de parameters niet.
    network.backward(Tensor({0.0f}, {1, 1}));

    adam.step(network);

    // Weight: 2 - 0.1 * 0.1 * 2 = 1.98
    // Bias blijft onveranderd.

    require_near(
        network.weights(0).data()[0],
        1.98f,
        1e-5f,
        "AdamW produced an incorrect weight update"
    );

    require_near(
        network.bias(0).data()[0],
        3.0f,
        1e-5f,
        "Weight decay incorrectly changed the bias"
    );
}

void test_weight_decay_validation() {
    bool rejected = false;

    try {
        Adam adam(0.001f, 0.9f, 0.999f, 1e-8f, -0.1f);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject a negative weight decay"
    );

    Adam adam;

    rejected = false;

    try {
        adam.set_weight_decay(
            std::numeric_limits<float>::infinity()
        );
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject an infinite weight decay"
    );

    require_near(
        adam.weight_decay(),
        0.0f,
        1e-8f,
        "Invalid weight decay changed the previous value"
    );
}

void test_weight_decay_is_decoupled() {
    Sequential baseline_network;
    baseline_network.add(
        Linear(
            Tensor({2.0f}, {1, 1}),
            Tensor({3.0f}, {1})
        )
    );

    Sequential decay_network;
    decay_network.add(
        Linear(
            Tensor({2.0f}, {1, 1}),
            Tensor({3.0f}, {1})
        )
    );

    Adam baseline_adam(0.1f);
    Adam decay_adam(0.1f, 0.9f, 0.999f, 1e-8f, 0.1f);

    const Tensor input({1.0f}, {1, 1});
    const Tensor gradient({1.0f}, {1, 1});

    baseline_network.forward(input);
    baseline_network.backward(gradient);

    decay_network.forward(input);
    decay_network.backward(gradient);

    baseline_adam.step(baseline_network);
    decay_adam.step(decay_network);

    require_near(
        baseline_network.weights(0).data()[0],
        1.9f,
        1e-5f,
        "Baseline Adam update is incorrect"
    );

    require_near(
        decay_network.weights(0).data()[0],
        1.88f,
        1e-5f,
        "Decoupled weight decay update is incorrect"
    );

    require_near(
        baseline_network.bias(0).data()[0],
        decay_network.bias(0).data()[0],
        1e-5f,
        "Weight decay should not affect the Adam bias update"
    );
}

void test_get_state() {
    Sequential network = create_network();
    Adam adam(0.1f);

    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    Tensor prediction = network.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    AdamState state = adam.get_state();

    require(state.initialized,
        "Adam state must be initialized after first step");

    require(state.time_step == 1,
        "Adam state must contain the current time step");

    require(state.network_metadata.layer_types.size() == 1,
        "Adam state must contain layer metadata");

    require(state.weight_m.size() == 1 &&
            state.weight_v.size() == 1 &&
            state.bias_m.size() == 1 &&
            state.bias_v.size() == 1,
        "Adam state must contain all moment vectors");
}

void test_set_state() {
    Sequential network_a = create_network();
    Sequential network_b = create_network();

    Adam original(0.1f);
    Adam restored(0.1f);

    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    // Eerste update met de oorspronkelijke optimizer.
    Tensor prediction = network_a.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network_a.backward(gradients);
    original.step(network_a);

    // Bewaar en herstel de optimizerstatus.
    AdamState state = original.get_state();
    restored.set_state(state);

    // Kopieer ook de netwerkparameters.
    // AdamState bevat namelijk geen modelparameters.
    std::vector<LayerParameters> parameters;

    for (std::size_t i = 0; i < network_a.size(); ++i)
    {
        parameters.push_back({
            network_a.layer_type(i),
            network_a.weights(i),
            network_a.bias(i),
            network_a.negative_slope(i)
        });
    }

    network_b.set_parameters(parameters);

    require(restored.time_step() == original.time_step(),
        "Restored Adam must have the original time step");

    // Voer dezelfde tweede update uit met beide netwerken.
    prediction = network_a.forward(input);
    gradients = mean_squared_error_backward(prediction, target);
    network_a.backward(gradients);
    original.step(network_a);

    prediction = network_b.forward(input);
    gradients = mean_squared_error_backward(prediction, target);
    network_b.backward(gradients);
    restored.step(network_b);

    require_near(
        network_a.weights(0).data()[0],
        network_b.weights(0).data()[0],
        1e-6f,
        "Restored Adam weight update differs from original"
    );

    require_near(
        network_a.bias(0).data()[0],
        network_b.bias(0).data()[0],
        1e-6f,
        "Restored Adam bias update differs from original"
    );

    require(restored.time_step() == original.time_step(),
        "Restored Adam time step did not advance correctly");
}


void test_overflow_does_not_modify_state() {
    Sequential network = create_network();
    Adam adam(0.1f);

    // Eerst een succesvolle stap uitvoeren.
    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    Tensor prediction = network.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    const float original_weight =
        network.weights(0).data()[0];

    const float original_bias =
        network.bias(0).data()[0];

    const AdamState original_state = adam.get_state();

    require(
        original_state.initialized &&
        original_state.time_step == 1,
        "Adam must have existing state before overflow test"
    );

    // Nulinput: de weight gradient wordt nul,
    // terwijl de bias gradient extreem groot blijft.
    const float extreme_gradient =
        std::numeric_limits<float>::max();

    Tensor zero_input({0.0f}, {1, 1});

    network.forward(zero_input);
    network.backward(
        Tensor({extreme_gradient}, {1, 1})
    );

    bool rejected = false;

    try {
        adam.step(network);
    }
    catch (const std::overflow_error&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject a gradient that causes moment overflow"
    );

    require(
        network.weights(0).data()[0] == original_weight,
        "Failed Adam step must not modify weights"
    );

    require(
        network.bias(0).data()[0] == original_bias,
        "Failed Adam step must not modify biases"
    );

    const AdamState state = adam.get_state();

    require(
        state.initialized == original_state.initialized,
        "Failed Adam step must preserve initialization state"
    );

    require(
        state.time_step == original_state.time_step,
        "Failed Adam step must not advance the time step"
    );

    require(
        state.weight_m[0].data() ==
            original_state.weight_m[0].data(),
        "Failed Adam step must preserve weight first moments"
    );

    require(
        state.weight_v[0].data() ==
            original_state.weight_v[0].data(),
        "Failed Adam step must preserve weight second moments"
    );

    require(
        state.bias_m[0].data() ==
            original_state.bias_m[0].data(),
        "Failed Adam step must preserve bias first moments"
    );

    require(
        state.bias_v[0].data() ==
            original_state.bias_v[0].data(),
        "Failed Adam step must preserve bias second moments"
    );
}

void test_invalid_state() {
    Sequential network = create_network();
    Adam adam(0.1f);

    // Bouw eerst een geldige, bestaande optimizerstatus op.
    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    Tensor prediction = network.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    const AdamState original_state = adam.get_state();

    require(
        original_state.initialized,
        "Adam must be initialized before invalid state test"
    );

    auto require_original_state_preserved = [&]() {
        const AdamState current_state = adam.get_state();

        require(
            current_state.initialized == original_state.initialized,
            "Invalid set_state changed Adam initialized status"
        );

        require(
            current_state.time_step == original_state.time_step,
            "Invalid set_state changed Adam time step"
        );

        require(
            current_state.network_metadata.layer_types ==
                original_state.network_metadata.layer_types,
            "Invalid set_state changed Adam layer metadata"
        );

        require_near(
            current_state.weight_m[0].data()[0],
            original_state.weight_m[0].data()[0],
            1e-6f,
            "Invalid set_state changed Adam weight m"
        );

        require_near(
            current_state.weight_v[0].data()[0],
            original_state.weight_v[0].data()[0],
            1e-6f,
            "Invalid set_state changed Adam weight v"
        );

        require_near(
            current_state.bias_m[0].data()[0],
            original_state.bias_m[0].data()[0],
            1e-6f,
            "Invalid set_state changed Adam bias m"
        );

        require_near(
            current_state.bias_v[0].data()[0],
            original_state.bias_v[0].data()[0],
            1e-6f,
            "Invalid set_state changed Adam bias v"
        );
    };

    AdamState invalid_state;
    invalid_state.initialized = true;

    bool rejected = false;

    try {
        adam.set_state(invalid_state);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject an initialized state without metadata"
    );

    require_original_state_preserved();
}



AdamState create_initialized_adam_state() {
    Sequential network = create_network();
    Adam adam(0.1f);

    Tensor input({2.0f}, {1, 1});
    Tensor target({0.0f}, {1, 1});

    Tensor prediction = network.forward(input);
    Tensor gradients =
        mean_squared_error_backward(prediction, target);

    network.backward(gradients);
    adam.step(network);

    return adam.get_state();
}

void test_negative_second_moments() {
    AdamState state = create_initialized_adam_state();
    Adam adam;

    // Negatief tweede gewichtsmoment.
    AdamState invalid_weight_state = state;
    invalid_weight_state.weight_v[0] =
        Tensor({-0.5f}, {1, 1});

    bool rejected = false;

    try {
        adam.set_state(invalid_weight_state);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject negative weight second moments"
    );

    // Negatief tweede biasmoment.
    AdamState invalid_bias_state = state;
    invalid_bias_state.bias_v[0] =
        Tensor({-0.5f}, {1});

    rejected = false;

    try {
        adam.set_state(invalid_bias_state);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject negative bias second moments"
    );
}

void test_mismatched_moment_shapes() {
    AdamState state = create_initialized_adam_state();
    Adam adam;

    // Weight m heeft shape {1, 1}; weight v krijgt {1, 2}.
    AdamState invalid_weight_state = state;
    invalid_weight_state.weight_v[0] =
        Tensor({0.0f, 0.0f}, {1, 2});

    bool rejected = false;

    try {
        adam.set_state(invalid_weight_state);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject mismatched weight moment shapes"
    );

    // Bias m heeft shape {1}; bias v krijgt {2}.
    AdamState invalid_bias_state = state;
    invalid_bias_state.bias_v[0] =
        Tensor({0.0f, 0.0f}, {2});

    rejected = false;

    try {
        adam.set_state(invalid_bias_state);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Adam must reject mismatched bias moment shapes"
    );
}


} // namespace

int main() {
    try {
        test_default_values();
        test_first_update();
        test_second_update();
        test_reset();
        test_invalid_parameters();
        test_weight_decay();
        test_weight_decay_validation();
        test_weight_decay_is_decoupled();
        test_get_state();
        test_set_state();
        test_overflow_does_not_modify_state();
        test_invalid_state();
        test_negative_second_moments();
        test_mismatched_moment_shapes();

        std::cout << "All Adam tests passed!\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Adam test failed: "
                  << error.what() << '\n';

        return 1;
    }
}
