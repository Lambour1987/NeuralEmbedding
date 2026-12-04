//30-11-2026
//3-12-2026
// 03-12-2026
//4-12-2026


#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

class TrainingHistory {
public:
    // ==================================================
    // TRAINING LOSS
    // ==================================================

    void append(float loss) {
        append_training(loss);
    }

    void append(const std::vector<float>& losses) {
        for (float loss : losses) {
            append_training(loss);
        }
    }

    void append_training(float loss) {
        validate_loss(loss);
        training_losses_.push_back(loss);
    }

    const std::vector<float>& losses() const {
        return training_losses_;
    }

    const std::vector<float>& training_losses() const {
        return training_losses_;
    }

    // ==================================================
    // VALIDATION LOSS
    // ==================================================

    void append_validation(float loss) {
        validate_loss(loss);
        validation_losses_.push_back(loss);
    }

    void append_validation(const std::vector<float>& losses) {
        for (float loss : losses) {
            append_validation(loss);
        }
    }

    const std::vector<float>& validation_losses() const {
        return validation_losses_;
    }

    // ==================================================
    // EARLY STOPPING RESULTS
    // ==================================================

    void set_early_stopping_result(
        float best_validation_loss,
        std::size_t best_epoch,
        bool stopped_early
    ) {
        validate_loss(best_validation_loss);

        if (best_epoch == 0) {
            throw std::invalid_argument(
                "Best epoch must be greater than zero"
            );
        }

        best_validation_loss_ = best_validation_loss;
        best_epoch_ = best_epoch;
        stopped_early_ = stopped_early;
    }

    std::optional<float> best_validation_loss() const {
        return best_validation_loss_;
    }

    std::optional<std::size_t> best_epoch() const {
        return best_epoch_;
    }

    bool stopped_early() const {
        return stopped_early_;
    }

    // ==================================================
    // GENERAL
    // ==================================================

    std::size_t size() const {
        return training_losses_.size();
    }

    std::size_t validation_size() const {
        return validation_losses_.size();
    }

    bool empty() const {
        return training_losses_.empty();
    }

    bool validation_empty() const {
        return validation_losses_.empty();
    }

    void clear() {
        training_losses_.clear();
        validation_losses_.clear();

        best_validation_loss_.reset();
        best_epoch_.reset();
        stopped_early_ = false;
    }

    // ==================================================
    // SET HISTORY
    // ==================================================

    void set_losses(std::vector<float> losses) {
        validate_losses(losses);
        training_losses_ = std::move(losses);
    }

    void set_validation_losses(std::vector<float> losses) {
        validate_losses(losses);
        validation_losses_ = std::move(losses);
    }

private:
    static void validate_loss(float loss) {
        if (!std::isfinite(loss)) {
            throw std::invalid_argument(
                "Training loss must be finite"
            );
        }
    }

    static void validate_losses(
        const std::vector<float>& losses
    ) {
        for (float loss : losses) {
            validate_loss(loss);
        }
    }

    std::vector<float> training_losses_;
    std::vector<float> validation_losses_;

    std::optional<float> best_validation_loss_;
    std::optional<std::size_t> best_epoch_;

    bool stopped_early_ = false;
};
