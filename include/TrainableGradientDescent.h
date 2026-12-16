//16-12-2026


#pragma once

#include "TrainableOptimizer.h"

class TrainableGradientDescent : public TrainableOptimizer {
public:
    explicit TrainableGradientDescent(float learning_rate);

    void step(Trainable& model) override;

    float learning_rate() const;

    void set_learning_rate(float learning_rate);

private:
    float learning_rate_;

    static void validate_learning_rate(float value);
};
