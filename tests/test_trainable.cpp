//15-12-2026
//16-12-2026 volledig aangepast

//16-12-2026

#include "Trainable.h"

#include <cassert>
#include <iostream>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <limits>

class TestTrainable : public Trainable {
public:
    TestTrainable()
        : weights_({1.0f, 2.0f}, {2}),
        gradients_({0.1f, 0.2f}, {2}),
        bias_({0.5f}, {1}),
        bias_gradient_({0.05f}, {1})
    {
        parameters_.push_back({
            "test.weights",
            &weights_,
            &gradients_
        });

        parameters_.push_back({
            "test.bias",
            &bias_,
            &bias_gradient_
        });
    }

    std::vector<Parameter*> parameters() override
    {
        std::vector<Parameter*> result;
        result.reserve(parameters_.size());

        for (Parameter& parameter : parameters_) {
            result.push_back(&parameter);
        }

        return result;
    }

    void apply_parameter_updates(
    const std::vector<ParameterUpdate>& updates
) override
{
    if (updates.size() != parameters_.size())
    {
        throw std::invalid_argument(
            "Parameter update count does not match parameter count."
        );
    }

    std::vector<Tensor> new_values;
    new_values.reserve(parameters_.size());

    for (const Parameter& parameter : parameters_)
    {
        const ParameterUpdate* matching_update = nullptr;

        for (const ParameterUpdate& update : updates)
        {
            if (update.name == parameter.name)
            {
                if (matching_update != nullptr)
                {
                    throw std::invalid_argument(
                        "Duplicate parameter update: " + update.name
                    );
                }

                matching_update = &update;
            }
        }

        if (matching_update == nullptr)
        {
            throw std::invalid_argument(
                "Missing parameter update: " + parameter.name
            );
        }

        if (matching_update->value.shape() != parameter.value->shape())
        {
            throw std::invalid_argument(
                "Parameter update shape mismatch: " + parameter.name
            );
        }

        for (float value : matching_update->value.data())
        {
            if (!std::isfinite(value))
            {
                throw std::invalid_argument(
                    "Parameter update contains non-finite values: "
                    + parameter.name
                );
            }
        }

        new_values.push_back(matching_update->value);
    }

    for (std::size_t i = 0; i < parameters_.size(); ++i)
    {
        *parameters_[i].value = std::move(new_values[i]);
    }
}

private:
    Tensor weights_;
    Tensor gradients_;

    Tensor bias_;
    Tensor bias_gradient_;

    std::vector<Parameter> parameters_;
};

void test_trainable_parameters()
{
    TestTrainable model;

    const auto parameters = model.parameters();

    assert(parameters.size() == 2);

    assert(parameters[0] != nullptr);
    assert(parameters[1] != nullptr);

    parameters[0]->validate();
    parameters[1]->validate();

    assert(parameters[0]->name == "test.weights");
    assert(parameters[1]->name == "test.bias");

    assert(parameters[0]->value->data()[0] == 1.0f);
    assert(parameters[0]->gradient->data()[1] == 0.2f);

    assert(parameters[1]->value->data()[0] == 0.5f);
    assert(parameters[1]->gradient->data()[0] == 0.05f);
}

void test_valid_parameter_update()
{
    TestTrainable model;

    Tensor new_weights({3.0f, 4.0f}, {2});
    Tensor new_bias({0.8f}, {1});

    model.apply_parameter_updates({
        {"test.weights", new_weights},
        {"test.bias", new_bias}
    });

    const auto parameters = model.parameters();

    assert(parameters[0]->value->data()[0] == 3.0f);
    assert(parameters[0]->value->data()[1] == 4.0f);
    assert(parameters[1]->value->data()[0] == 0.8f);
}
void test_unknown_parameter_update()
{
    TestTrainable model;

    Tensor new_weights({3.0f, 4.0f}, {2});
    Tensor unknown_value({0.8f}, {1});

    bool threw = false;

    try
    {
        model.apply_parameter_updates({
            {"test.weights", new_weights},
            {"unknown.weights", unknown_value}
        });
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    assert(threw);

    // Original weights must remain unchanged.
    assert(model.parameters()[0]->value->data()[0] == 1.0f);
    assert(model.parameters()[0]->value->data()[1] == 2.0f);

    // Original bias must remain unchanged.
    assert(model.parameters()[1]->value->data()[0] == 0.5f);
}

void test_invalid_shape_update()
{
    TestTrainable model;

    Tensor wrong_shape({3.0f, 4.0f, 5.0f}, {3});

    bool threw = false;

    try
    {
        model.apply_parameter_updates({
            {"test.weights", wrong_shape}
        });
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    assert(threw);
    assert(model.parameters()[0]->value->data()[0] == 1.0f);
}

void test_non_finite_update()
{
    TestTrainable model;

    Tensor invalid_weights({
        3.0f,
        std::numeric_limits<float>::quiet_NaN()
    }, {2});

    bool threw = false;

    try
    {
        model.apply_parameter_updates({
            {"test.weights", invalid_weights}
        });
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    assert(threw);
    assert(model.parameters()[0]->value->data()[0] == 1.0f);
}

void test_missing_parameter_update()
{
    TestTrainable model;

    bool threw = false;

    try
    {
        model.apply_parameter_updates({});
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    assert(threw);
    assert(model.parameters()[0]->value->data()[0] == 1.0f);
}

void test_duplicate_parameter_update()
{
    TestTrainable model;

    Tensor first({3.0f, 4.0f}, {2});
    Tensor second({5.0f, 6.0f}, {2});

    bool threw = false;

    try
    {
        model.apply_parameter_updates({
            {"test.weights", first},
            {"test.weights", second}
        });
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    assert(threw);
    assert(model.parameters()[0]->value->data()[0] == 1.0f);
}

void test_transactional_update_rollback()
{
    TestTrainable model;

    Tensor valid_weights({3.0f, 4.0f}, {2});
    Tensor invalid_bias({0.8f, 0.9f}, {2});

    bool threw = false;

    try
    {
        model.apply_parameter_updates({
            {"test.weights", valid_weights},
            {"test.bias", invalid_bias}
        });
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    assert(threw);

    const auto parameters = model.parameters();

    // Original weights must remain unchanged.
    assert(parameters[0]->value->data()[0] == 1.0f);
    assert(parameters[0]->value->data()[1] == 2.0f);

    // Original bias must remain unchanged.
    assert(parameters[1]->value->data()[0] == 0.5f);
}

int main()
{
    test_trainable_parameters();
    test_valid_parameter_update();
    test_unknown_parameter_update();
    test_invalid_shape_update();
    test_non_finite_update();
    test_missing_parameter_update();
    test_duplicate_parameter_update();
    test_transactional_update_rollback();

    std::cout << "All Trainable tests passed!\n";

    return 0;
}