//1-12-2026

#pragma once

#include "Evaluator.h"
#include "Optimizer.h"
#include "Sequential.h"
#include "Tensor.h"
#include "Trainer.h"

#include <vector>

void run_optimizer_comparison(
    Sequential& gradient_descent_network,
    Sequential& momentum_network,
    Sequential& adam_network,
    Optimizer& comparison_gd,
    Optimizer& comparison_momentum,
    Optimizer& comparison_adam,
    Trainer& trainer,
    Evaluator& evaluator,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets
);