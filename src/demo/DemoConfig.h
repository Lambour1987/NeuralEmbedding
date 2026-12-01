//1-12-2026

#pragma once

#include <cstddef>

namespace demo_config {

    // Training
    inline constexpr std::size_t epochs = 3;
    inline constexpr std::size_t batch_size = 5;

    // Optimizers
    inline constexpr float gradient_descent_learning_rate = 0.1f;

    inline constexpr float momentum_learning_rate = 0.1f;
    inline constexpr float momentum_coefficient = 0.9f;

    inline constexpr float adam_learning_rate = 0.001f;

    // Checkpoints
    inline constexpr char checkpoint_file[] =
        "mini_batch_relu.nnckpt";

    inline constexpr char resume_checkpoint_file[] =
        "training_resume.nnckpt";
}