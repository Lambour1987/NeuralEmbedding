//30-11-2026

#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

class TrainingHistory {
public:
    void append(float loss) {
        if (!std::isfinite(loss)) {
            throw std::invalid_argument(
                "Training loss must be finite"
            );
        }

        losses_.push_back(loss);
    }

    void append(const std::vector<float>& losses) {
        for (float loss : losses) {
            append(loss);
        }
    }

    const std::vector<float>& losses() const {
        return losses_;
    }

    std::size_t size() const {
        return losses_.size();
    }

    bool empty() const {
        return losses_.empty();
    }

    void clear() {
        losses_.clear();
    }

    void set_losses(std::vector<float> losses) {
        for (float loss : losses) {
            if (!std::isfinite(loss)) {
                throw std::invalid_argument(
                    "Training history contains a non-finite loss"
                );
            }
        }

        losses_ = std::move(losses);
    }

private:
    std::vector<float> losses_;
};