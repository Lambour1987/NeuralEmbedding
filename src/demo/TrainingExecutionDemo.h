//1-12-2026


#pragma once

#include "Evaluator.h"
#include "ModelSerializer.h"
#include "Optimizer.h"
#include "Sequential.h"
#include "Tensor.h"
#include "Trainer.h"

#include <cstddef>
#include <string>
#include <vector>

void run_training_execution_demo(
    Sequential& online_network,
    Sequential& mini_batch_network,
    Sequential& leaky_network,
    Optimizer& optimizer,
    Trainer& trainer,
    ModelSerializer& serializer,
    Evaluator& evaluator,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets,
    const std::string& checkpoint_file,
    std::size_t epochs,
    std::size_t batch_size
);
