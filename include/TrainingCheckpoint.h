//30-11-2026

#pragma once

#include "GradientDescent.h"
#include "Sequential.h"
#include "TrainingHistory.h"

#include <cstddef>
#include <cstdint>
#include <string>

enum class TrainingMode : std::uint8_t {
    Online = 0,
    MiniBatch = 1
};

struct TrainingState {
    std::size_t completed_epochs = 0;
    std::size_t batch_size = 1;
    TrainingMode mode = TrainingMode::Online;
};

class TrainingCheckpoint {
public:
    // Bestaande API: checkpoint zonder expliciete loss-geschiedenis.
    void save(
        const Sequential& network,
        const GradientDescent& optimizer,
        const TrainingState& state,
        const std::string& filename
    ) const;

    void load(
        Sequential& network,
        GradientDescent& optimizer,
        TrainingState& state,
        const std::string& filename
    ) const;

    // Nieuwe API: checkpoint inclusief loss-geschiedenis.
    void save(
        const Sequential& network,
        const GradientDescent& optimizer,
        const TrainingState& state,
        const TrainingHistory& history,
        const std::string& filename
    ) const;

    void load(
        Sequential& network,
        GradientDescent& optimizer,
        TrainingState& state,
        TrainingHistory& history,
        const std::string& filename
    ) const;
};