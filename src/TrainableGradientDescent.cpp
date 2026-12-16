//16-12-26  


#include "TrainableGradientDescent.h"

#include <cmath>
#include <stdexcept>
#include <vector>

TrainableGradientDescent::TrainableGradientDescent(
    float learning_rate
)
    : learning_rate_(learning_rate)
{
    validate_learning_rate(learning_rate_);
}

void TrainableGradientDescent::step(Trainable& model)
{
    const std::vector<Parameter*> parameters = model.parameters();

    if (parameters.empty())
    {
        throw std::invalid_argument(
            "Cannot optimize a model without parameters."
        );
    }

    std::vector<ParameterUpdate> updates;
    updates.reserve(parameters.size());

    for (const Parameter* parameter : parameters)
    {
        if (parameter == nullptr)
        {
            throw std::invalid_argument(
                "Model contains a null parameter."
            );
        }

        parameter->validate();

        const Tensor& value = *parameter->value;
        const Tensor& gradient = *parameter->gradient;

        std::vector<float> updated_values;
        updated_values.reserve(value.size());

        for (std::size_t i = 0; i < value.size(); ++i)
        {
            const double updated =
                static_cast<double>(value.data()[i]) -
                static_cast<double>(learning_rate_) *
                static_cast<double>(gradient.data()[i]);

            const float result = static_cast<float>(updated);

            if (!std::isfinite(result))
            {
                throw std::overflow_error(
                    "Gradient Descent produced a non-finite parameter."
                );
            }

            updated_values.push_back(result);
        }

        updates.push_back({
            parameter->name,
            Tensor(std::move(updated_values), value.shape())
        });
    }

    // Pas de parameters pas toe nadat alle updates berekend zijn.
    model.apply_parameter_updates(updates);
}

float TrainableGradientDescent::learning_rate() const
{
    return learning_rate_;
}

void TrainableGradientDescent::set_learning_rate(float learning_rate)
{
    validate_learning_rate(learning_rate);
    learning_rate_ = learning_rate;
}

void TrainableGradientDescent::validate_learning_rate(float value)
{
    if (!std::isfinite(value) || value <= 0.0f)
    {
        throw std::invalid_argument(
            "Learning rate must be a positive finite number."
        );
    }
}
