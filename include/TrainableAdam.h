//16-12-2026
//16-12-2026: Helemaal vervangen


#pragma once

#include "TrainableOptimizer.h"
#include "TrainableAdamState.h"

#include <cstdint>

// Adam optimizer with decoupled weight decay (AdamW).
//
// Maintains first and second gradient moments for each parameter.
// Optimizer state can be saved and restored independently.
//
// Weight decay is applied to every registered parameter.
class TrainableAdam : public TrainableOptimizer {
public:
    explicit TrainableAdam(
        float learning_rate = 0.001f,
        float beta1 = 0.9f,
        float beta2 = 0.999f,
        float epsilon = 1e-8f,
        float weight_decay = 0.0f
    );

    // Performs one optimization step on the model.
    void step(Trainable& model) override;

    // Learning rate.
    float learning_rate() const;
    void set_learning_rate(float value);

    // Exponential decay rate for the first moment.
    float beta1() const;
    void set_beta1(float value);

    // Exponential decay rate for the second moment.
    float beta2() const;
    void set_beta2(float value);

    // Numerical stability constant.
    float epsilon() const;
    void set_epsilon(float value);

    // Decoupled weight decay coefficient.
    float weight_decay() const;
    void set_weight_decay(float value);

    // Number of completed optimization steps.
    std::uint64_t time_step() const;

    // Retrieve or restore optimizer state.
    TrainableAdamState get_state() const;
    void set_state(const TrainableAdamState& state);

    // Reset optimizer state and timestep.
    void reset();

private:
    float learning_rate_;
    float beta1_;
    float beta2_;
    float epsilon_;
    float weight_decay_;

    TrainableAdamState state_;

    static void validate_learning_rate(float value);
    static void validate_beta(float value);
    static void validate_epsilon(float value);
    static void validate_weight_decay(float value);

    static void validate_state(const TrainableAdamState& state);
};
