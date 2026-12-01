//1-12-2026

#pragma once

#include "Evaluator.h"
#include "Trainer.h"
#include "Tensor.h"

#include <string>
#include <vector>

void run_training_resume_demo(
    Trainer& trainer,
    Evaluator& evaluator,
    const std::vector<Tensor>& inputs,
    const std::vector<Tensor>& targets,
    const std::string& checkpoint_file
);