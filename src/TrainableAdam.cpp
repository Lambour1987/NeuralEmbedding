//16-12-2026
//16-12-2026: Volledig opnieuw

#include "TrainableAdam.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

TrainableAdam::TrainableAdam(
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay
)
    : learning_rate_(learning_rate),
      beta1_(beta1),
      beta2_(beta2),
      epsilon_(epsilon),
      weight_decay_(weight_decay)
{
    validate_learning_rate(learning_rate_);
    validate_beta(beta1_);
    validate_beta(beta2_);
    validate_epsilon(epsilon_);
    validate_weight_decay(weight_decay_);
}

// ------------------------------------------------------------
// Configuration validation
// ------------------------------------------------------------

void TrainableAdam::validate_learning_rate(float value)
{
    if (!std::isfinite(value) || value <= 0.0f) {
        throw std::invalid_argument(
            "Learning rate must be a positive finite number."
        );
    }
}

void TrainableAdam::validate_beta(float value)
{
    if (!std::isfinite(value) || value < 0.0f || value >= 1.0f) {
        throw std::invalid_argument(
            "Adam beta must be finite and in the range [0, 1)."
        );
    }
}

void TrainableAdam::validate_epsilon(float value)
{
    if (!std::isfinite(value) || value <= 0.0f) {
        throw std::invalid_argument(
            "Adam epsilon must be a positive finite number."
        );
    }
}

void TrainableAdam::validate_weight_decay(float value)
{
    if (!std::isfinite(value) || value < 0.0f) {
        throw std::invalid_argument(
            "Weight decay must be a non-negative finite number."
        );
    }
}

// ------------------------------------------------------------
// Configuration accessors
// ------------------------------------------------------------

float TrainableAdam::learning_rate() const
{
    return learning_rate_;
}

void TrainableAdam::set_learning_rate(float value)
{
    validate_learning_rate(value);
    learning_rate_ = value;
}

float TrainableAdam::beta1() const
{
    return beta1_;
}

void TrainableAdam::set_beta1(float value)
{
    validate_beta(value);
    beta1_ = value;
}

float TrainableAdam::beta2() const
{
    return beta2_;
}

void TrainableAdam::set_beta2(float value)
{
    validate_beta(value);
    beta2_ = value;
}

float TrainableAdam::epsilon() const
{
    return epsilon_;
}

void TrainableAdam::set_epsilon(float value)
{
    validate_epsilon(value);
    epsilon_ = value;
}

float TrainableAdam::weight_decay() const
{
    return weight_decay_;
}

void TrainableAdam::set_weight_decay(float value)
{
    validate_weight_decay(value);
    weight_decay_ = value;
}

// ------------------------------------------------------------
// Optimizer state
// ------------------------------------------------------------

std::uint64_t TrainableAdam::time_step() const
{
    return state_.time_step;
}

TrainableAdamState TrainableAdam::get_state() const
{
    return state_;
}

void TrainableAdam::set_state(const TrainableAdamState& state)
{
    validate_state(state);

    TrainableAdamState next_state = state;
    state_ = std::move(next_state);
}

void TrainableAdam::reset()
{
    state_ = TrainableAdamState{};
}

// ------------------------------------------------------------
// State validation
// ------------------------------------------------------------

void TrainableAdam::validate_state(
    const TrainableAdamState& state
)
{
    if (!state.initialized) {
        if (state.time_step != 0 ||
            !state.parameter_names.empty() ||
            !state.parameter_shapes.empty() ||
            !state.first_moments.empty() ||
            !state.second_moments.empty()) {
            throw std::invalid_argument(
                "Uninitialized Adam state contains data."
            );
        }

        return;
    }

    if (state.time_step == 0) {
        throw std::invalid_argument(
            "Initialized Adam state must have a positive time step."
        );
    }

    const std::size_t count = state.parameter_names.size();

    if (count == 0 ||
        state.parameter_shapes.size() != count ||
        state.first_moments.size() != count ||
        state.second_moments.size() != count) {
        throw std::invalid_argument(
            "Adam state parameter and moment counts do not match."
        );
    }

    for (std::size_t i = 0; i < count; ++i) {
        if (state.parameter_names[i].empty()) {
            throw std::invalid_argument(
                "Adam state contains an empty parameter name."
            );
        }

        for (std::size_t j = 0; j < i; ++j) {
            if (state.parameter_names[i] == state.parameter_names[j]) {
                throw std::invalid_argument(
                    "Adam state contains duplicate parameter names."
                );
            }
        }

        const Tensor& first = state.first_moments[i];
        const Tensor& second = state.second_moments[i];

        if (first.shape() != second.shape() ||
            first.shape() != state.parameter_shapes[i]) {
            throw std::invalid_argument(
                "Adam moment and parameter shapes do not match."
            );
        }

        for (std::size_t j = 0; j < first.size(); ++j) {
            if (!std::isfinite(first.data()[j]) ||
                !std::isfinite(second.data()[j]) ||
                second.data()[j] < 0.0f) {
                throw std::invalid_argument(
                    "Adam state contains invalid moment values."
                );
            }
        }
    }
}

// ------------------------------------------------------------
// Optimization step
// ------------------------------------------------------------

void TrainableAdam::step(Trainable& model)
{
    const std::vector<Parameter*> parameters = model.parameters();

    if (parameters.empty()) {
        throw std::invalid_argument(
            "Cannot optimize a model without parameters."
        );
    }

    // Validate and collect parameter metadata.
    std::vector<std::string> parameter_names;
    std::vector<std::vector<std::size_t>> parameter_shapes;

    parameter_names.reserve(parameters.size());
    parameter_shapes.reserve(parameters.size());

    for (const Parameter* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::invalid_argument(
                "Model contains a null parameter."
            );
        }

        parameter->validate();

        if (std::find(
                parameter_names.begin(),
                parameter_names.end(),
                parameter->name
            ) != parameter_names.end()) {
            throw std::invalid_argument(
                "Model contains duplicate parameter names."
            );
        }

        parameter_names.push_back(parameter->name);
        parameter_shapes.push_back(parameter->value->shape());
    }

    validate_state(state_);

    if (state_.initialized) {
        if (state_.parameter_names != parameter_names ||
            state_.parameter_shapes != parameter_shapes) {
            throw std::invalid_argument(
                "Adam state does not match the model parameters."
            );
        }
    }

    // Prevent timestep overflow.
    if (state_.time_step ==
        std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error(
            "Adam time step overflow."
        );
    }

    const std::uint64_t next_time_step = state_.time_step + 1;

    // Adam bias correction.
    const double correction1 =
        1.0 - std::pow(
            static_cast<double>(beta1_),
            static_cast<double>(next_time_step)
        );

    const double correction2 =
        1.0 - std::pow(
            static_cast<double>(beta2_),
            static_cast<double>(next_time_step)
        );

    if (!std::isfinite(correction1) ||
        !std::isfinite(correction2) ||
        correction1 <= 0.0 ||
        correction2 <= 0.0) {
        throw std::overflow_error(
            "Adam bias correction produced an invalid value."
        );
    }

    // Prepare all updates and optimizer moments.
    std::vector<Tensor> next_first_moments;
    std::vector<Tensor> next_second_moments;
    std::vector<ParameterUpdate> updates;

    next_first_moments.reserve(parameters.size());
    next_second_moments.reserve(parameters.size());
    updates.reserve(parameters.size());

    for (std::size_t p = 0; p < parameters.size(); ++p) {
        const Parameter& parameter = *parameters[p];

        const Tensor& value = *parameter.value;
        const Tensor& gradient = *parameter.gradient;

        const Tensor* previous_first = nullptr;
        const Tensor* previous_second = nullptr;

        if (state_.initialized) {
            previous_first = &state_.first_moments[p];
            previous_second = &state_.second_moments[p];
        }

        std::vector<float> first_values;
        std::vector<float> second_values;
        std::vector<float> updated_values;

        first_values.reserve(value.size());
        second_values.reserve(value.size());
        updated_values.reserve(value.size());

        for (std::size_t i = 0; i < value.size(); ++i) {
            const double current_gradient =
                static_cast<double>(gradient.data()[i]);

            const double old_first = previous_first
                ? static_cast<double>(previous_first->data()[i])
                : 0.0;

            const double old_second = previous_second
                ? static_cast<double>(previous_second->data()[i])
                : 0.0;

            const double first =
                static_cast<double>(beta1_) * old_first +
                (1.0 - static_cast<double>(beta1_)) *
                current_gradient;

            const double second =
                static_cast<double>(beta2_) * old_second +
                (1.0 - static_cast<double>(beta2_)) *
                current_gradient * current_gradient;

            const double corrected_first = first / correction1;
            const double corrected_second = second / correction2;

            if (!std::isfinite(first) ||
                !std::isfinite(second) ||
                !std::isfinite(corrected_first) ||
                !std::isfinite(corrected_second) ||
                corrected_second < 0.0) {
                throw std::overflow_error(
                    "Adam produced invalid moment values."
                );
            }

            const double adam_update =
                static_cast<double>(learning_rate_) *
                corrected_first /
                (
                    std::sqrt(corrected_second) +
                    static_cast<double>(epsilon_)
                );

            // Decoupled weight decay (AdamW):
            // Weight decay is applied separately from the gradient
            // and therefore does not affect the Adam moments.
            // It currently applies to every registered parameter.
            const double decay_update =
                static_cast<double>(learning_rate_) *
                static_cast<double>(weight_decay_) *
                static_cast<double>(value.data()[i]);

            const double updated =
                static_cast<double>(value.data()[i]) -
                adam_update -
                decay_update;

            const float first_result = static_cast<float>(first);
            const float second_result = static_cast<float>(second);
            const float updated_result = static_cast<float>(updated);

            if (!std::isfinite(first_result) ||
                !std::isfinite(second_result) ||
                !std::isfinite(updated_result)) {
                throw std::overflow_error(
                    "Adam produced a non-finite parameter or moment."
                );
            }

            first_values.push_back(first_result);
            second_values.push_back(second_result);
            updated_values.push_back(updated_result);
        }

        next_first_moments.emplace_back(
            std::move(first_values),
            value.shape()
        );

        next_second_moments.emplace_back(
            std::move(second_values),
            value.shape()
        );

        updates.push_back({
            parameter.name,
            Tensor(std::move(updated_values), value.shape())
        });
    }

    // Prepare the next optimizer state.
    TrainableAdamState next_state;

    next_state.initialized = true;
    next_state.time_step = next_time_step;

    next_state.parameter_names = std::move(parameter_names);
    next_state.parameter_shapes = std::move(parameter_shapes);

    next_state.first_moments = std::move(next_first_moments);
    next_state.second_moments = std::move(next_second_moments);

    // Apply parameter updates first.
    // Commit optimizer state only after the model accepts the updates.
    model.apply_parameter_updates(updates);

    state_ = std::move(next_state);
}
