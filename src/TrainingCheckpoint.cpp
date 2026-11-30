//30-11-2026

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

// Versie 2 bevat ook de loss-geschiedenis.
constexpr std::uint32_t FORMAT_VERSION = 2;

constexpr std::uint64_t MAX_HISTORY_ENTRIES = 10'000'000;

template <typename T>
void write_value(std::ostream& stream, const T& value)
{
    stream.write(
        reinterpret_cast<const char*>(&value),
        sizeof(T)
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
        sizeof(T)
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

    if (history.size() > MAX_HISTORY_ENTRIES) {
        throw std::invalid_argument(
            "Training history exceeds supported limit"
        );
    }

    for (float loss : history.losses()) {
        if (!std::isfinite(loss)) {
            throw std::invalid_argument(
                "Training history contains a non-finite loss"
            );
        }
    }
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
// Nieuwe API: opslaan inclusief loss-geschiedenis.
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
        std::ios::binary
    );

    if (!file) {
        throw std::runtime_error(
            "Could not open training checkpoint for writing"
        );
    }

    file.write(MAGIC, sizeof(MAGIC));

    write_value(file, FORMAT_VERSION);

    const auto completed_epochs =
        static_cast<std::uint64_t>(state.completed_epochs);

    const auto batch_size =
        static_cast<std::uint64_t>(state.batch_size);

    const auto history_size =
        static_cast<std::uint64_t>(history.size());

    write_value(file, completed_epochs);
    write_value(file, optimizer.learning_rate());
    write_value(file, batch_size);

    const auto mode =
        static_cast<std::uint8_t>(state.mode);

    write_value(file, mode);

    // Schrijf eerst het aantal losswaarden.
    write_value(file, history_size);

    // Schrijf vervolgens alle losswaarden.
    for (float loss : history.losses()) {
        write_value(file, loss);
    }

    // Het model blijft de laatste sectie.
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
// Nieuwe API: laden inclusief loss-geschiedenis.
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

    if (version != FORMAT_VERSION) {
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

    const auto history_size =
        read_value<std::uint64_t>(file);

    if (completed_epochs >
            std::numeric_limits<std::size_t>::max() ||
        batch_size >
            std::numeric_limits<std::size_t>::max() ||
        history_size >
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

    if (history_size > MAX_HISTORY_ENTRIES) {
        throw std::runtime_error(
            "Training history exceeds supported limit"
        );
    }

    const auto mode =
        static_cast<TrainingMode>(mode_value);

    if (mode == TrainingMode::Online && batch_size != 1) {
        throw std::runtime_error(
            "Online training checkpoint must have batch size 1"
        );
    }

    // Lees de volledige geschiedenis eerst tijdelijk in.
    std::vector<float> loaded_losses;
    loaded_losses.reserve(
        static_cast<std::size_t>(history_size)
    );

    for (std::uint64_t i = 0; i < history_size; ++i) {
        const float loss = read_value<float>(file);

        if (!std::isfinite(loss)) {
            throw std::runtime_error(
                "Invalid loss value in training checkpoint"
            );
        }

        loaded_losses.push_back(loss);
    }

    // Maak tijdelijk een gevalideerde geschiedenis.
    TrainingHistory loaded_history;
    loaded_history.set_losses(std::move(loaded_losses));

    // ModelSerializer controleert het model en past het pas
    // toe wanneer de volledige modeldata geldig is.
    ModelSerializer serializer;
    serializer.load(network, file);

    // Pas de overige trainingsgegevens pas daarna toe.
    optimizer.set_learning_rate(learning_rate);

    state.completed_epochs =
        static_cast<std::size_t>(completed_epochs);

    state.batch_size =
        static_cast<std::size_t>(batch_size);

    state.mode = mode;

    history = std::move(loaded_history);
}