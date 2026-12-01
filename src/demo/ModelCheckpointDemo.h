// 1-12-2026

#pragma once

#include "Evaluator.h"
#include "ModelSerializer.h"
#include "Sequential.h"
#include "Tensor.h"

#include <string>
#include <vector>

void run_model_checkpoint_demo(
    Sequential& mini_batch_network,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets,
    ModelSerializer& serializer,
    Evaluator& evaluator,
    const std::string& checkpoint_file
);