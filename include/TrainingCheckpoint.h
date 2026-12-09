//30-11-2026
//8-12-2026


//30-11-2026

#pragma once

#include "Optimizer.h"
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
    // Checkpoint zonder expliciete loss-geschiedenis.
    void save(
        const Sequential& network,
        const Optimizer& optimizer,
        const TrainingState& state,
        const std::string& filename
    ) const;

    void load(
        Sequential& network,
        Optimizer& optimizer,
        TrainingState& state,
        const std::string& filename
    ) const;

    // Checkpoint inclusief loss-geschiedenis.
    void save(
        const Sequential& network,
        const Optimizer& optimizer,
        const TrainingState& state,
        const TrainingHistory& history,
        const std::string& filename
    ) const;

    void load(
        Sequential& network,
        Optimizer& optimizer,
        TrainingState& state,
        TrainingHistory& history,
        const std::string& filename
    ) const;
};
