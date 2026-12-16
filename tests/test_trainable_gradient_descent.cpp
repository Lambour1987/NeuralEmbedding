//16-12-26

#include "TrainableGradientDescent.h"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <limits>

#include <vector>

class GradientDescentTestModel : public Trainable
{
public:
    explicit GradientDescentTestModel(float first_weight_gradient = 0.1f)
        : weights_({1.0f, 2.0f}, {2}),
        weight_gradients_({first_weight_gradient, 0.2f}, {2}),
        bias_({0.5f}, {1}),
        bias_gradients_({0.05f}, {1})
    {
        parameters_.push_back({
            "test.weights", &weights_, &weight_gradients_
        });
        parameters_.push_back({
            "test.bias", &bias_, &bias_gradients_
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
        if (updates.size() != parameters_.size())
            throw std::invalid_argument("Incorrect update count.");

        for (const auto& update : updates)
        {
            bool found = false;

            for (const auto& parameter : parameters_)
            {
                if (parameter.name == update.name)
                {
                    if (parameter.value->shape() != update.value.shape())
                        throw std::invalid_argument("Shape mismatch.");

                    *parameter.value = update.value;
                    found = true;
                    break;
                }
            }

            if (!found)
                throw std::invalid_argument("Unknown parameter.");
        }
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
void test_non_finite_gradient()
{
    GradientDescentTestModel model(
        std::numeric_limits<float>::quiet_NaN()
    );

    TrainableGradientDescent optimizer(0.1f);

    const float original_weight = model.weights().data()[0];
    const float original_bias = model.bias().data()[0];

    bool threw = false;

    try
    {
        optimizer.step(model);
    }
    catch (const std::overflow_error&)
    {
        threw = true;
    }

    assert(threw);

    // Geen enkele parameter mag gewijzigd zijn.
    assert(model.weights().data()[0] == original_weight);
    assert(model.bias().data()[0] == original_bias);
}

int main()
{
    GradientDescentTestModel model;
    TrainableGradientDescent optimizer(0.1f);

    optimizer.step(model);

    assert(std::abs(model.weights().data()[0] - 0.99f) < 0.00001f);
    assert(std::abs(model.weights().data()[1] - 1.98f) < 0.00001f);
    assert(std::abs(model.bias().data()[0] - 0.495f) < 0.00001f);

    test_non_finite_gradient();

    std::cout << "All Trainable Gradient Descent tests passed!\n";

    return 0;
}