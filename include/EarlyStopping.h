//4-12-2026

#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

struct EarlyStoppingConfig {
    std::size_t patience = 5;
    float min_delta = 0.0f;
};

class EarlyStopping {
public:
    explicit EarlyStopping(
        EarlyStoppingConfig config = {}
    )
        : config_(config)
    {
        if (config_.patience == 0) {
            throw std::invalid_argument(
                "Early stopping patience must be greater than zero"
            );
        }

        if (!std::isfinite(config_.min_delta) ||
            config_.min_delta < 0.0f) {
            throw std::invalid_argument(
                "Early stopping min_delta must be finite and non-negative"
            );
        }
    }

    bool update(float validation_loss)
    {
        if (!std::isfinite(validation_loss) ||
            validation_loss < 0.0f) {
            throw std::invalid_argument(
                "Validation loss must be finite and non-negative"
            );
        }

        const bool improved =
            !has_best_loss_ ||
            (validation_loss < best_loss_ &&
             best_loss_ - validation_loss > config_.min_delta);

        if (improved) {
            best_loss_ = validation_loss;
            has_best_loss_ = true;
            epochs_without_improvement_ = 0;
            return true;
        }

        if (epochs_without_improvement_ < config_.patience) {
            ++epochs_without_improvement_;
        }

        return false;
    }

    bool should_stop() const
    {
        return epochs_without_improvement_ >= config_.patience;
    }

    float best_loss() const
    {
        return best_loss_;
    }

    bool has_best_loss() const
    {
        return has_best_loss_;
    }

    std::size_t epochs_without_improvement() const
    {
        return epochs_without_improvement_;
    }

private:
    EarlyStoppingConfig config_;

    float best_loss_ = std::numeric_limits<float>::max();
    bool has_best_loss_ = false;

    std::size_t epochs_without_improvement_ = 0;
};
