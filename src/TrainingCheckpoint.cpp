//30-11-2026
// 04-12-2026

#include "TrainingCheckpoint.h"

#include "ModelSerializer.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr char MAGIC[8] = {
    'N', 'N', 'T', 'C', 'K', 'P', 'T', '1'
};

// Versie 2: alleen training losses.
// Versie 3: training losses en validation losses.
constexpr std::uint32_t FORMAT_VERSION = 3;
constexpr std::uint32_t LEGACY_FORMAT_VERSION = 2;

constexpr std::uint64_t MAX_HISTORY_ENTRIES = 10'000'000;

template <typename T>
void write_value(std::ostream& stream, const T& value)
{
    stream.write(
        reinterpret_cast<const char*>(&value),
        static_cast<std::streamsize>(sizeof(T))
    );

    if (!stream) {
        throw std::runtime_error(
            "Failed to write training checkpoint"
        );
    }
}

template <typename T>
T read_value(std::istream& stream)
{
    T value{};

    stream.read(
        reinterpret_cast<char*>(&value),
        static_cast<std::streamsize>(sizeof(T))
    );

    if (!stream) {
        throw std::runtime_error(
            "Failed to read training checkpoint"
        );
    }

    return value;
}

void validate_state(
    const GradientDescent& optimizer,
    const TrainingState& state,
    const TrainingHistory& history
)
{
    const float learning_rate = optimizer.learning_rate();

    if (!std::isfinite(learning_rate) ||
        learning_rate <= 0.0f) {
        throw std::invalid_argument(
            "Invalid learning rate in training state"
        );
    }

    if (state.batch_size == 0) {
        throw std::invalid_argument(
            "Batch size must be greater than zero"
        );
    }

    if (state.mode != TrainingMode::Online &&
        state.mode != TrainingMode::MiniBatch) {
        throw std::invalid_argument(
            "Invalid training mode"
        );
    }

    if (state.mode == TrainingMode::Online &&
        state.batch_size != 1) {
        throw std::invalid_argument(
            "Online training requires batch size 1"
        );
    }

    const auto training_size =
        static_cast<std::uint64_t>(history.size());

    const auto validation_size =
        static_cast<std::uint64_t>(history.validation_size());

    if (training_size > MAX_HISTORY_ENTRIES ||
        validation_size > MAX_HISTORY_ENTRIES - training_size) {
        throw std::invalid_argument(
            "Training history exceeds supported limit"
        );
    }

    for (float loss : history.training_losses()) {
        if (!std::isfinite(loss)) {
            throw std::invalid_argument(
                "Training history contains a non-finite loss"
            );
        }
    }

    for (float loss : history.validation_losses()) {
        if (!std::isfinite(loss)) {
            throw std::invalid_argument(
                "Validation history contains a non-finite loss"
            );
        }
    }
}

std::vector<float> read_history(
    std::istream& stream,
    std::uint64_t history_size
)
{
    if (history_size > MAX_HISTORY_ENTRIES ||
        history_size > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error(
            "Training history exceeds supported limit"
        );
    }

    std::vector<float> losses;
    losses.reserve(static_cast<std::size_t>(history_size));

    for (std::uint64_t i = 0; i < history_size; ++i) {
        const float loss = read_value<float>(stream);

        if (!std::isfinite(loss)) {
            throw std::runtime_error(
                "Checkpoint contains a non-finite loss"
            );
        }

        losses.push_back(loss);
    }

    return losses;
}

} // namespace

// --------------------------------------------------
// Oude API: opslaan zonder expliciete geschiedenis.
// --------------------------------------------------

void TrainingCheckpoint::save(
    const Sequential& network,
    const GradientDescent& optimizer,
    const TrainingState& state,
    const std::string& filename
) const
{
    const TrainingHistory empty_history;

    save(
        network,
        optimizer,
        state,
        empty_history,
        filename
    );
}

// --------------------------------------------------
// Oude API: laden zonder expliciete geschiedenis.
// --------------------------------------------------

void TrainingCheckpoint::load(
    Sequential& network,
    GradientDescent& optimizer,
    TrainingState& state,
    const std::string& filename
) const
{
    TrainingHistory ignored_history;

    load(
        network,
        optimizer,
        state,
        ignored_history,
        filename
    );
}

// --------------------------------------------------
// Nieuwe API: opslaan inclusief beide loss-histories.
// --------------------------------------------------

void TrainingCheckpoint::save(
    const Sequential& network,
    const GradientDescent& optimizer,
    const TrainingState& state,
    const TrainingHistory& history,
    const std::string& filename
) const
{
    validate_state(optimizer, state, history);

    std::ofstream file(
        filename,
        std::ios::binary | std::ios::trunc
    );

    if (!file) {
        throw std::runtime_error(
            "Could not open training checkpoint for writing"
        );
    }

    file.write(MAGIC, sizeof(MAGIC));

    if (!file) {
        throw std::runtime_error(
            "Failed to write training checkpoint header"
        );
    }

    write_value(file, FORMAT_VERSION);

    const auto completed_epochs =
        static_cast<std::uint64_t>(state.completed_epochs);

    const auto batch_size =
        static_cast<std::uint64_t>(state.batch_size);

    const auto training_history_size =
        static_cast<std::uint64_t>(history.size());

    const auto validation_history_size =
        static_cast<std::uint64_t>(history.validation_size());

    write_value(file, completed_epochs);
    write_value(file, optimizer.learning_rate());
    write_value(file, batch_size);

    const auto mode =
        static_cast<std::uint8_t>(state.mode);

    write_value(file, mode);

    // Versie 3: eerst beide aantallen.
    write_value(file, training_history_size);
    write_value(file, validation_history_size);

    // Daarna de training losses.
    for (float loss : history.training_losses()) {
        write_value(file, loss);
    }

    // Daarna de validation losses.
    for (float loss : history.validation_losses()) {
        write_value(file, loss);
    }

    // De modeldata blijft de laatste sectie.
    ModelSerializer serializer;
    serializer.save(network, file);

    file.flush();

    if (!file) {
        throw std::runtime_error(
            "Failed to finish writing training checkpoint"
        );
    }
}

// --------------------------------------------------
// Nieuwe API: laden inclusief beide loss-histories.
// Ondersteunt versie 2 en versie 3.
// --------------------------------------------------

void TrainingCheckpoint::load(
    Sequential& network,
    GradientDescent& optimizer,
    TrainingState& state,
    TrainingHistory& history,
    const std::string& filename
) const
{
    std::ifstream file(
        filename,
        std::ios::binary
    );

    if (!file) {
        throw std::runtime_error(
            "Could not open training checkpoint for reading"
        );
    }

    char magic[sizeof(MAGIC)]{};

    file.read(magic, sizeof(magic));

    if (!file ||
        std::memcmp(magic, MAGIC, sizeof(MAGIC)) != 0) {
        throw std::runtime_error(
            "Invalid training checkpoint header"
        );
    }

    const auto version =
        read_value<std::uint32_t>(file);

    if (version != LEGACY_FORMAT_VERSION &&
        version != FORMAT_VERSION) {
        throw std::runtime_error(
            "Unsupported training checkpoint version"
        );
    }

    const auto completed_epochs =
        read_value<std::uint64_t>(file);

    const float learning_rate =
        read_value<float>(file);

    const auto batch_size =
        read_value<std::uint64_t>(file);

    const auto mode_value =
        read_value<std::uint8_t>(file);

    if (completed_epochs >
            std::numeric_limits<std::size_t>::max() ||
        batch_size >
            std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error(
            "Training checkpoint values exceed supported limits"
        );
    }

    if (!std::isfinite(learning_rate) ||
        learning_rate <= 0.0f) {
        throw std::runtime_error(
            "Invalid learning rate in training checkpoint"
        );
    }

    if (batch_size == 0) {
        throw std::runtime_error(
            "Invalid batch size in training checkpoint"
        );
    }

    if (mode_value >
        static_cast<std::uint8_t>(TrainingMode::MiniBatch)) {
        throw std::runtime_error(
            "Invalid training mode in training checkpoint"
        );
    }

    const auto mode =
        static_cast<TrainingMode>(mode_value);

    if (mode == TrainingMode::Online && batch_size != 1) {
        throw std::runtime_error(
            "Online training checkpoint must have batch size 1"
        );
    }

    // Lees de aantallen volgens de juiste bestandsversie.
    const auto training_history_size =
        read_value<std::uint64_t>(file);

    std::uint64_t validation_history_size = 0;

    if (version == FORMAT_VERSION) {
        validation_history_size =
            read_value<std::uint64_t>(file);
    }

    if (training_history_size > MAX_HISTORY_ENTRIES ||
        validation_history_size >
            MAX_HISTORY_ENTRIES - training_history_size) {
        throw std::runtime_error(
            "Training history exceeds supported limit"
        );
    }

    // Lees beide reeksen eerst tijdelijk in.
    auto loaded_training_losses =
        read_history(file, training_history_size);

    auto loaded_validation_losses =
        read_history(file, validation_history_size);

    TrainingHistory loaded_history;

    loaded_history.set_losses(
        std::move(loaded_training_losses)
    );

    loaded_history.set_validation_losses(
        std::move(loaded_validation_losses)
    );

    // ModelSerializer controleert de volledige modeldata,
    // inclusief onverwachte extra bytes.
    ModelSerializer serializer;
    serializer.load(network, file);

    // Pas de overige gegevens pas toe na succesvol laden.
    optimizer.set_learning_rate(learning_rate);

    state.completed_epochs =
        static_cast<std::size_t>(completed_epochs);

    state.batch_size =
        static_cast<std::size_t>(batch_size);

    state.mode = mode;

    history = std::move(loaded_history);
}
