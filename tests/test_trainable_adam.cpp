//16-12-2026


#include "TrainableAdam.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <limits>

class AdamTestModel : public Trainable {
public:
    AdamTestModel()
        : weights_({1.0f, 2.0f}, {2}),
          weight_gradients_({0.1f, 0.2f}, {2}),
          bias_({0.5f}, {1}),
          bias_gradients_({0.05f}, {1})
    {
        parameters_.push_back({
            "test.weights",
            &weights_,
            &weight_gradients_
        });

        parameters_.push_back({
            "test.bias",
            &bias_,
            &bias_gradients_
        });
    }

    std::vector<Parameter*> parameters() override
    {
        return {
            &parameters_[0],
            &parameters_[1]
        };
    }

    void apply_parameter_updates(
        const std::vector<ParameterUpdate>& updates
    ) override
    {
        if (updates.size() != parameters_.size()) {
            throw std::invalid_argument(
                "Incorrect number of parameter updates."
            );
        }

        std::vector<Tensor> staged_values;
        staged_values.reserve(parameters_.size());

        for (const Parameter& parameter : parameters_) {
            const ParameterUpdate* matching_update = nullptr;

            for (const ParameterUpdate& update : updates) {
                if (update.name == parameter.name) {
                    if (matching_update != nullptr) {
                        throw std::invalid_argument(
                            "Duplicate parameter update."
                        );
                    }

                    matching_update = &update;
                }
            }

            if (matching_update == nullptr) {
                throw std::invalid_argument(
                    "Missing parameter update."
                );
            }

            if (matching_update->value.shape() !=
                parameter.value->shape()) {
                throw std::invalid_argument(
                    "Parameter shape mismatch."
                );
            }

            staged_values.push_back(matching_update->value);
        }

        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            *parameters_[i].value = std::move(staged_values[i]);
        }
    }

    void set_weight_gradients(const Tensor& gradients)
    {
        weight_gradients_ = gradients;
    }

    const Tensor& weights() const { return weights_; }
    const Tensor& bias() const { return bias_; }



private:
    Tensor weights_;
    Tensor weight_gradients_;
    Tensor bias_;
    Tensor bias_gradients_;

    std::vector<Parameter> parameters_;
};


void test_first_adam_update()
{
    AdamTestModel model;
    TrainableAdam optimizer;

    optimizer.step(model);

    const float expected_weight_0 =
        1.0f - 0.001f;

    const float expected_weight_1 =
        2.0f - 0.001f;

    const float expected_bias =
        0.5f - 0.001f;

    constexpr float tolerance = 1e-6f;

    assert(std::fabs(
        model.weights().data()[0] - expected_weight_0
    ) < tolerance);

    assert(std::fabs(
        model.weights().data()[1] - expected_weight_1
    ) < tolerance);

    assert(std::fabs(
        model.bias().data()[0] - expected_bias
    ) < tolerance);

    assert(optimizer.time_step() == 1);
}


void test_multiple_adam_updates()
{
    AdamTestModel model;
    TrainableAdam optimizer;

    optimizer.step(model);
    optimizer.step(model);

    assert(optimizer.time_step() == 2);

    assert(model.weights().data()[0] < 0.999f);
    assert(model.weights().data()[1] < 1.999f);
    assert(model.bias().data()[0] < 0.499f);
}


void test_weight_decay()
{
    AdamTestModel model;

    TrainableAdam optimizer(
        0.001f,
        0.9f,
        0.999f,
        1e-8f,
        0.1f
    );

    optimizer.step(model);

    assert(model.weights().data()[0] < 0.999f);
    assert(model.weights().data()[1] < 1.999f);
    assert(model.bias().data()[0] < 0.499f);
}


void test_weight_decay_effect()
{
    AdamTestModel model_without_decay;
    AdamTestModel model_with_decay;

    TrainableAdam optimizer_without_decay(
        0.001f, 0.9f, 0.999f, 1e-8f, 0.0f
    );

    TrainableAdam optimizer_with_decay(
        0.001f, 0.9f, 0.999f, 1e-8f, 0.1f
    );

    optimizer_without_decay.step(model_without_decay);
    optimizer_with_decay.step(model_with_decay);

    assert(
        model_with_decay.weights().data()[0] <
        model_without_decay.weights().data()[0]
    );
}


void test_adamw_exact_update()
{
    AdamTestModel model;

    constexpr float learning_rate = 0.001f;
    constexpr float weight_decay = 0.1f;

    TrainableAdam optimizer(
        learning_rate,
        0.9f,
        0.999f,
        1e-8f,
        weight_decay
    );

    optimizer.step(model);

    // Bij de eerste Adam-update is de genormaliseerde
    // Adam-update voor deze positieve gradients ongeveer 1.
    const double adam_update =
        static_cast<double>(learning_rate);

    // AdamW past weight decay afzonderlijk toe.
    const double expected_weight =
        1.0 - adam_update -
        static_cast<double>(learning_rate) *
        static_cast<double>(weight_decay) * 1.0;

    constexpr double tolerance = 1e-6;

    assert(std::fabs(
        static_cast<double>(model.weights().data()[0]) -
        expected_weight
    ) < tolerance);
}



void test_adam_state_restore()
{
    AdamTestModel original_model;
    AdamTestModel restored_model;

    TrainableAdam original_optimizer;
    TrainableAdam temporary_optimizer;
    TrainableAdam restored_optimizer;

    // Beide modellen en optimizers doen hun eerste update.
    original_optimizer.step(original_model);
    temporary_optimizer.step(restored_model);

    // Bewaar de state van de oorspronkelijke optimizer.
    const TrainableAdamState saved_state =
        original_optimizer.get_state();

    assert(saved_state.initialized);
    assert(saved_state.time_step == 1);

    // Herstel de state in een nieuwe optimizer.
    restored_optimizer.set_state(saved_state);

    assert(restored_optimizer.time_step() == 1);

    // Beide modellen gaan verder met dezelfde optimizer-state.
    original_optimizer.step(original_model);
    restored_optimizer.step(restored_model);

    assert(original_optimizer.time_step() == 2);
    assert(restored_optimizer.time_step() == 2);

    constexpr float tolerance = 1e-6f;

    assert(std::fabs(
        original_model.weights().data()[0] -
        restored_model.weights().data()[0]
    ) < tolerance);

    assert(std::fabs(
        original_model.weights().data()[1] -
        restored_model.weights().data()[1]
    ) < tolerance);

    assert(std::fabs(
        original_model.bias().data()[0] -
        restored_model.bias().data()[0]
    ) < tolerance);
}

void test_adam_state_restore_with_changed_gradients()
{
    AdamTestModel original_model;
    AdamTestModel restored_model;

    TrainableAdam original_optimizer;
    TrainableAdam temporary_optimizer;
    TrainableAdam restored_optimizer;

    // Eerste stap met dezelfde gradients.
    original_optimizer.step(original_model);
    temporary_optimizer.step(restored_model);

    // Bewaar en herstel de optimizer-state.
    const TrainableAdamState saved_state =
        original_optimizer.get_state();

    restored_optimizer.set_state(saved_state);

    // Verander de gradients van beide modellen op dezelfde manier.
    const Tensor changed_gradients(
        {0.35f, 0.15f},
        {2}
    );

    original_model.set_weight_gradients(changed_gradients);
    restored_model.set_weight_gradients(changed_gradients);

    // Beide optimizers moeten nu identiek verder trainen.
    original_optimizer.step(original_model);
    restored_optimizer.step(restored_model);

    assert(original_optimizer.time_step() == 2);
    assert(restored_optimizer.time_step() == 2);

    constexpr float tolerance = 1e-6f;

    for (std::size_t i = 0; i < 2; ++i)
    {
        assert(std::fabs(
            original_model.weights().data()[i] -
            restored_model.weights().data()[i]
        ) < tolerance);
    }

    assert(std::fabs(
        original_model.bias().data()[0] -
        restored_model.bias().data()[0]
    ) < tolerance);
}


void test_adam_rejects_invalid_state()
{
    TrainableAdam optimizer;

    TrainableAdamState invalid_state;
    invalid_state.initialized = true;
    invalid_state.time_step = 0;

    bool exception_thrown = false;

    try {
        optimizer.set_state(invalid_state);
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    // De optimizer moet na de mislukte restore
    // nog steeds een lege, ongewijzigde state hebben.
    assert(optimizer.time_step() == 0);
    assert(!optimizer.get_state().initialized);
}


void test_adam_rejects_incomplete_state()
{
    TrainableAdam optimizer;

    TrainableAdamState invalid_state;
    invalid_state.initialized = true;
    invalid_state.time_step = 1;

    invalid_state.parameter_names = {"weights"};
    invalid_state.parameter_shapes = {{2}};

    // De first_moments en second_moments ontbreken bewust.

    bool exception_thrown = false;

    try {
        optimizer.set_state(invalid_state);
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);
    assert(optimizer.time_step() == 0);
    assert(!optimizer.get_state().initialized);
}


void test_adam_rejects_negative_second_moment()
{
    TrainableAdam optimizer;

    TrainableAdamState invalid_state;
    invalid_state.initialized = true;
    invalid_state.time_step = 1;

    invalid_state.parameter_names = {"weights"};
    invalid_state.parameter_shapes = {{2}};

    invalid_state.first_moments.emplace_back(
        std::vector<float>{0.1f, 0.2f},
        std::vector<std::size_t>{2}
    );

    invalid_state.second_moments.emplace_back(
        std::vector<float>{0.01f, -0.02f},
        std::vector<std::size_t>{2}
    );

    bool exception_thrown = false;

    try {
        optimizer.set_state(invalid_state);
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);
    assert(optimizer.time_step() == 0);
    assert(!optimizer.get_state().initialized);
}



void test_invalid_configuration()
{
    bool threw = false;

    try {
        TrainableAdam optimizer(0.0f);
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);

    threw = false;

    try {
        TrainableAdam optimizer(0.001f, 1.0f);
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);

    threw = false;

    try {
        TrainableAdam optimizer(
            0.001f, 0.9f, 0.999f, -1.0f
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);

    threw = false;

    try {
        TrainableAdam optimizer(
            0.001f, 0.9f, 0.999f, 1e-8f, -0.1f
        );
    }
    catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);
}


void test_adam_rejects_mismatched_model_state()
{
    AdamTestModel model;
    TrainableAdam original_optimizer;

    // Maak eerst een geldige optimizer-state.
    original_optimizer.step(model);

    TrainableAdamState invalid_state =
        original_optimizer.get_state();

    // Verander bewust één parameternaam.
    invalid_state.parameter_names[0] = "different.weights";

    TrainableAdam restored_optimizer;
    restored_optimizer.set_state(invalid_state);

    // De state is intern geldig, maar hoort niet bij dit model.
    bool exception_thrown = false;

    try {
        restored_optimizer.step(model);
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    // De mislukte stap mag de optimizer-state niet wijzigen.
    assert(restored_optimizer.time_step() == 1);
}


void test_adam_rejects_nan_gradient()
{
    AdamTestModel model;

    model.set_weight_gradients(
        Tensor(
            {NAN, 0.2f},
            {2}
        )
    );

    TrainableAdam optimizer;

    bool exception_thrown = false;

    try {
        optimizer.step(model);
    }
    catch (const std::overflow_error&) {
        exception_thrown = true;
    }

    assert(exception_thrown);

    // Er mag geen update of state zijn vastgelegd.
    assert(optimizer.time_step() == 0);
    assert(!optimizer.get_state().initialized);

    assert(std::fabs(model.weights().data()[0] - 1.0f) < 1e-6f);
    assert(std::fabs(model.weights().data()[1] - 2.0f) < 1e-6f);
}


void test_adam_rejects_infinite_gradient()
{
    AdamTestModel model;

    model.set_weight_gradients(
        Tensor(
            {std::numeric_limits<float>::infinity(), 0.2f},
            {2}
        )
    );

    TrainableAdam optimizer;

    bool exception_thrown = false;

    try {
        optimizer.step(model);
    }
    catch (const std::overflow_error&) {
        exception_thrown = true;
    }

    assert(exception_thrown);
    assert(optimizer.time_step() == 0);
    assert(!optimizer.get_state().initialized);

    assert(std::fabs(model.weights().data()[0] - 1.0f) < 1e-6f);
    assert(std::fabs(model.weights().data()[1] - 2.0f) < 1e-6f);
}
void test_adam_failed_step_preserves_existing_state()
{
    AdamTestModel model;
    TrainableAdam optimizer;

    // Eerste stap moet succesvol zijn.
    optimizer.step(model);

    const Tensor weights_before = model.weights();
    const Tensor bias_before = model.bias();
    const TrainableAdamState state_before =
        optimizer.get_state();

    assert(optimizer.time_step() == 1);

    // Maak de volgende stap ongeldig.
    model.set_weight_gradients(
        Tensor(
            {std::numeric_limits<float>::quiet_NaN(), 0.2f},
            {2}
        )
    );

    bool exception_thrown = false;

    try
    {
        optimizer.step(model);
    }
    catch (const std::overflow_error&)
    {
        exception_thrown = true;
    }

    assert(exception_thrown);

    // Modelparameters mogen niet veranderd zijn.
    for (std::size_t i = 0; i < weights_before.size(); ++i)
    {
        assert(std::fabs(
            model.weights().data()[i] -
            weights_before.data()[i]
        ) < 1e-6f);
    }

    assert(std::fabs(
        model.bias().data()[0] -
        bias_before.data()[0]
    ) < 1e-6f);

    // Optimizer-state moet exact behouden blijven.
    const TrainableAdamState state_after =
        optimizer.get_state();

    assert(state_after.initialized);
    assert(state_after.time_step == state_before.time_step);
    assert(state_after.parameter_names == state_before.parameter_names);
    assert(state_after.parameter_shapes == state_before.parameter_shapes);

    for (std::size_t p = 0; p < state_before.first_moments.size(); ++p)
    {
        for (std::size_t i = 0; i < state_before.first_moments[p].size(); ++i)
        {
            assert(
                state_after.first_moments[p].data()[i] ==
                state_before.first_moments[p].data()[i]
            );

            assert(
                state_after.second_moments[p].data()[i] ==
                state_before.second_moments[p].data()[i]
            );
        }
    }
}


class EmptyTrainableModel : public Trainable {
public:
    std::vector<Parameter*> parameters() override
    {
        return {};
    }

    void apply_parameter_updates(
        const std::vector<ParameterUpdate>&
    ) override
    {
        assert(false && "No updates should be applied.");
    }
};


void test_adam_rejects_empty_model()
{
    EmptyTrainableModel model;
    TrainableAdam optimizer;

    bool exception_thrown = false;

    try {
        optimizer.step(model);
    }
    catch (const std::invalid_argument&) {
        exception_thrown = true;
    }

    assert(exception_thrown);
    assert(optimizer.time_step() == 0);
    assert(!optimizer.get_state().initialized);
}


int main()
{
    AdamTestModel model;

    assert(model.weights().size() == 2);
    assert(model.bias().size() == 1);

    test_first_adam_update();
    test_multiple_adam_updates();
    test_weight_decay();
    test_weight_decay_effect();
    test_adamw_exact_update();
    test_adam_state_restore();
    test_adam_state_restore_with_changed_gradients();
    test_adam_rejects_incomplete_state();
    test_adam_rejects_negative_second_moment();
    test_adam_rejects_invalid_state();
    test_invalid_configuration();
    test_adam_rejects_mismatched_model_state();
    test_adam_rejects_nan_gradient();
    test_adam_rejects_infinite_gradient();
    test_adam_failed_step_preserves_existing_state();
    test_adam_rejects_empty_model();
    
    std::cout << "TrainableAdam test fixture initialized successfully.\n";

    return 0;
}
