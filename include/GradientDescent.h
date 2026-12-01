
#pragma once

#include "Optimizer.h"

#include <cmath>
#include <stdexcept>

class GradientDescent : public Optimizer {
public:
    explicit GradientDescent(float learning_rate)
        : learning_rate_(learning_rate)
    {
        if (!std::isfinite(learning_rate_) ||
            learning_rate_ <= 0.0f) {
            throw std::invalid_argument(
                "Learning rate must be a positive finite number"
            );
        }
    }

    void step(Sequential& network) override {
        network.update_parameters(learning_rate_);
    }

    float learning_rate() const override {
        return learning_rate_;
    }

    void set_learning_rate(float learning_rate) override {
        if (!std::isfinite(learning_rate) ||
            learning_rate <= 0.0f) {
            throw std::invalid_argument(
                "Learning rate must be a positive finite number"
            );
        }

        learning_rate_ = learning_rate;
    }

private:
    float learning_rate_;
};
