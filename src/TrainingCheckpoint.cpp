//30-11-2026
// 04-12-2026: volledige vervangen
// 8-12-26: volledig vervangen

#include "TrainingCheckpoint.h"

#include "ModelSerializer.h"
#include "GradientDescent.h"
#include "Momentum.h"
#include "Adam.h"
#include "OptimizerState.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include <optional>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif



static_assert(std::is_copy_constructible_v<Sequential>);
static_assert(std::is_nothrow_move_assignable_v<GradientDescent>);
static_assert(std::is_nothrow_move_assignable_v<Momentum>);
static_assert(std::is_nothrow_move_assignable_v<Adam>);
static_assert(std::is_nothrow_move_assignable_v<TrainingHistory>);


namespace {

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
constexpr char MAGIC[8] = {
    'N', 'N', 'T', 'C', 'K', 'P', 'T', '1'
};

constexpr std::uint32_t FORMAT_VERSION = 5;
constexpr std::uint32_t PREVIOUS_FORMAT_VERSION = 4;
constexpr std::uint32_t LEGACY_FORMAT_VERSION = 3;
constexpr std::uint32_t OLDEST_FORMAT_VERSION = 2;

constexpr std::uint64_t MAX_HISTORY_ENTRIES = 10'000'000;

constexpr std::uint32_t MAX_STATE_TENSOR_RANK = 8;
constexpr std::uint64_t MAX_STATE_TENSOR_ELEMENTS = 10'000'000;
constexpr std::uint64_t MAX_STATE_LAYERS = 1024;

// ------------------------------------------------------------
// Tensor
// ------------------------------------------------------------

void write_state_tensor(std::ostream& out, const Tensor& tensor)
{
    const auto& shape = tensor.shape();
    const auto& data = tensor.data();

    if (shape.empty() || shape.size() > MAX_STATE_TENSOR_RANK)
        throw std::runtime_error("Invalid optimizer tensor rank.");

    std::uint64_t element_count = 1;

    for (const std::size_t dimension : shape)
    {
        if (dimension == 0 ||
            dimension > MAX_STATE_TENSOR_ELEMENTS ||
            element_count > MAX_STATE_TENSOR_ELEMENTS / dimension)
        {
            throw std::runtime_error("Invalid optimizer tensor dimensions.");
        }

        element_count *= static_cast<std::uint64_t>(dimension);
    }

    if (element_count != data.size())
        throw std::runtime_error("Optimizer tensor shape does not match its data.");

    write_value(out, static_cast<std::uint32_t>(shape.size()));

    for (const std::size_t dimension : shape)
        write_value(out, static_cast<std::uint64_t>(dimension));

    write_value(out, element_count);

    for (const float value : data)
    {
        if (!std::isfinite(value))
            throw std::runtime_error("Optimizer tensor contains a non-finite value.");

        write_value(out, value);
    }
}

Tensor read_state_tensor(std::istream& in)
{
    const std::uint32_t rank = read_value<std::uint32_t>(in);

    if (rank == 0 || rank > MAX_STATE_TENSOR_RANK)
        throw std::runtime_error("Invalid optimizer tensor rank in checkpoint.");

    std::vector<std::size_t> shape;
    shape.reserve(rank);

    std::uint64_t calculated_count = 1;

    for (std::uint32_t i = 0; i < rank; ++i)
    {
        const std::uint64_t dimension = read_value<std::uint64_t>(in);

        if (dimension == 0 ||
            dimension > MAX_STATE_TENSOR_ELEMENTS ||
            calculated_count > MAX_STATE_TENSOR_ELEMENTS / dimension ||
            dimension > std::numeric_limits<std::size_t>::max())
        {
            throw std::runtime_error("Invalid optimizer tensor dimensions in checkpoint.");
        }

        calculated_count *= dimension;
        shape.push_back(static_cast<std::size_t>(dimension));
    }

    const std::uint64_t stored_count = read_value<std::uint64_t>(in);

    if (stored_count != calculated_count)
        throw std::runtime_error("Optimizer tensor element count does not match its shape.");

    std::vector<float> data;
    data.reserve(static_cast<std::size_t>(stored_count));

    for (std::uint64_t i = 0; i < stored_count; ++i)
    {
        const float value = read_value<float>(in);

        if (!std::isfinite(value))
            throw std::runtime_error("Checkpoint contains a non-finite optimizer tensor value.");

        data.push_back(value);
    }

    return Tensor(std::move(data), std::move(shape));
}

// ------------------------------------------------------------
// Tensor vectors
// ------------------------------------------------------------

void write_state_tensors(std::ostream& out, const std::vector<Tensor>& tensors)
{
    if (tensors.size() > MAX_STATE_LAYERS)
        throw std::runtime_error("Too many optimizer state tensors.");

    write_value(out, static_cast<std::uint64_t>(tensors.size()));

    for (const Tensor& tensor : tensors)
        write_state_tensor(out, tensor);
}

std::vector<Tensor> read_state_tensors(std::istream& in)
{
    const std::uint64_t count = read_value<std::uint64_t>(in);

    if (count > MAX_STATE_LAYERS)
        throw std::runtime_error("Too many optimizer state tensors in checkpoint.");

    std::vector<Tensor> tensors;
    tensors.reserve(static_cast<std::size_t>(count));

    for (std::uint64_t i = 0; i < count; ++i)
        tensors.push_back(read_state_tensor(in));

    return tensors;
}

// ------------------------------------------------------------
// Network metadata
// ------------------------------------------------------------

void validate_optimizer_metadata(const OptimizerNetworkMetadata& metadata)
{
    if (metadata.layer_types.size() != metadata.negative_slopes.size())
        throw std::runtime_error("Optimizer network metadata is inconsistent.");

    if (metadata.layer_types.size() > MAX_STATE_LAYERS)
        throw std::runtime_error("Too many layers in optimizer metadata.");

    for (std::size_t i = 0; i < metadata.layer_types.size(); ++i)
    {
        const auto type = static_cast<std::uint8_t>(metadata.layer_types[i]);
        const float slope = metadata.negative_slopes[i];

        if (type > static_cast<std::uint8_t>(LayerType::Tanh))
            throw std::runtime_error("Invalid layer type in optimizer metadata.");

        if (!std::isfinite(slope) || slope < 0.0f)
            throw std::runtime_error("Invalid negative slope in optimizer metadata.");
    }
}

void write_optimizer_metadata(
    std::ostream& out,
    const OptimizerNetworkMetadata& metadata)
{
    validate_optimizer_metadata(metadata);

    write_value(out, static_cast<std::uint64_t>(metadata.layer_types.size()));

    for (std::size_t i = 0; i < metadata.layer_types.size(); ++i)
    {
        write_value(out, static_cast<std::uint8_t>(metadata.layer_types[i]));
        write_value(out, metadata.negative_slopes[i]);
    }
}

OptimizerNetworkMetadata read_optimizer_metadata(std::istream& in)
{
    const std::uint64_t count = read_value<std::uint64_t>(in);

    if (count > MAX_STATE_LAYERS)
        throw std::runtime_error("Too many layers in optimizer checkpoint metadata.");

    OptimizerNetworkMetadata metadata;
    metadata.layer_types.reserve(static_cast<std::size_t>(count));
    metadata.negative_slopes.reserve(static_cast<std::size_t>(count));

    for (std::uint64_t i = 0; i < count; ++i)
    {
        const auto raw_type = read_value<std::uint8_t>(in);
        const float slope = read_value<float>(in);

        if (raw_type > static_cast<std::uint8_t>(LayerType::Tanh))
            throw std::runtime_error("Invalid layer type in optimizer checkpoint.");

        if (!std::isfinite(slope) || slope < 0.0f)
            throw std::runtime_error("Invalid negative slope in optimizer checkpoint.");

        metadata.layer_types.push_back(static_cast<LayerType>(raw_type));
        metadata.negative_slopes.push_back(slope);
    }

    validate_optimizer_metadata(metadata);
    return metadata;
}
// ------------------------------------------------------------
// Momentum state
// ------------------------------------------------------------

void write_momentum_state(std::ostream& out, const MomentumState& state)
{
    // Gebruik de bestaande validatie van Momentum zelf.
    Momentum validator(0.01f);
    validator.set_state(state);

    write_value(out, static_cast<std::uint8_t>(state.initialized ? 1 : 0));

    if (!state.initialized)
        return;

    write_optimizer_metadata(out, state.network_metadata);
    write_state_tensors(out, state.weight_velocity);
    write_state_tensors(out, state.bias_velocity);
}

MomentumState read_momentum_state(std::istream& in)
{
    const std::uint8_t initialized = read_value<std::uint8_t>(in);

    if (initialized > 1)
        throw std::runtime_error("Invalid Momentum initialized flag.");

    MomentumState state;
    state.initialized = initialized != 0;

    if (state.initialized)
    {
        state.network_metadata = read_optimizer_metadata(in);
        state.weight_velocity = read_state_tensors(in);
        state.bias_velocity = read_state_tensors(in);
    }

    // Controleer ook de interne consistentie van de ingelezen state.
    Momentum validator(0.01f);
    validator.set_state(state);

    return state;
}

// ------------------------------------------------------------
// Adam state
// ------------------------------------------------------------

void write_adam_state(std::ostream& out, const AdamState& state)
{
    // Gebruik de bestaande validatie van Adam zelf.
    Adam validator(0.001f);
    validator.set_state(state);

    write_value(out, static_cast<std::uint8_t>(state.initialized ? 1 : 0));

    if (!state.initialized)
        return;

    write_optimizer_metadata(out, state.network_metadata);
    write_value(out, state.time_step);

    write_state_tensors(out, state.weight_m);
    write_state_tensors(out, state.weight_v);
    write_state_tensors(out, state.bias_m);
    write_state_tensors(out, state.bias_v);
}

AdamState read_adam_state(std::istream& in)
{
    const std::uint8_t initialized = read_value<std::uint8_t>(in);

    if (initialized > 1)
        throw std::runtime_error("Invalid Adam initialized flag.");

    AdamState state;
    state.initialized = initialized != 0;

    if (state.initialized)
    {
        state.network_metadata = read_optimizer_metadata(in);
        state.time_step = read_value<std::uint64_t>(in);

        state.weight_m = read_state_tensors(in);
        state.weight_v = read_state_tensors(in);
        state.bias_m = read_state_tensors(in);
        state.bias_v = read_state_tensors(in);
    }

    // Controleer ook de interne consistentie van de ingelezen state.
    Adam validator(0.001f);
    validator.set_state(state);

    return state;
}

// ------------------------------------------------------------
// Optimizer configuration and state
// ------------------------------------------------------------

void write_optimizer_payload(
    std::ostream& out,
    const Optimizer& optimizer)
{
    const auto optimizer_type = optimizer.type();

    write_value(
        out,
        static_cast<std::uint8_t>(optimizer_type)
    );

    switch (optimizer_type)
    {
    case OptimizerType::GradientDescent:
    {
        const auto* gd =
            dynamic_cast<const GradientDescent*>(&optimizer);

        if (gd == nullptr)
            throw std::runtime_error(
                "Optimizer type does not match GradientDescent."
            );

        write_value(out, gd->l2_lambda());
        write_value(out, gd->l1_lambda());

        break;
    }

    case OptimizerType::Momentum:
    {
        const auto* momentum =
            dynamic_cast<const Momentum*>(&optimizer);

        if (momentum == nullptr)
            throw std::runtime_error(
                "Optimizer type does not match Momentum."
            );

        write_value(out, momentum->momentum());

        write_momentum_state(
            out,
            momentum->get_state()
        );

        break;
    }

    case OptimizerType::Adam:
    {
        const auto* adam =
            dynamic_cast<const Adam*>(&optimizer);

        if (adam == nullptr)
            throw std::runtime_error(
                "Optimizer type does not match Adam."
            );

        write_value(out, adam->beta1());
        write_value(out, adam->beta2());
        write_value(out, adam->epsilon());
        write_value(out, adam->weight_decay());

        write_adam_state(
            out,
            adam->get_state()
        );

        break;
    }

    default:
        throw std::runtime_error(
            "Unsupported optimizer type."
        );
    }
}

void read_optimizer_payload(
    std::istream& in,
    Optimizer& optimizer)
{
    const auto raw_type = read_value<std::uint8_t>(in);

    if (raw_type > static_cast<std::uint8_t>(OptimizerType::Adam))
        throw std::runtime_error("Invalid optimizer type in checkpoint.");

    const auto saved_type = static_cast<OptimizerType>(raw_type);

    if (saved_type != optimizer.type())
        throw std::runtime_error(
            "Checkpoint optimizer type does not match the supplied optimizer.");

    switch (saved_type)
    {
    case OptimizerType::GradientDescent:
    {
        auto* gd = dynamic_cast<GradientDescent*>(&optimizer);
        if (gd == nullptr)
            throw std::runtime_error(
                "Optimizer type does not match GradientDescent.");

        const float l2_lambda = read_value<float>(in);
        const float l1_lambda = read_value<float>(in);

        gd->set_l2_lambda(l2_lambda);
        gd->set_l1_lambda(l1_lambda);
        break;
    }

    case OptimizerType::Momentum:
    {
        auto* momentum = dynamic_cast<Momentum*>(&optimizer);
        if (momentum == nullptr)
            throw std::runtime_error(
                "Optimizer type does not match Momentum.");

        const float momentum_factor = read_value<float>(in);
        MomentumState state = read_momentum_state(in);

        momentum->set_momentum(momentum_factor);
        momentum->set_state(state);
        break;
    }

    case OptimizerType::Adam:
    {
        auto* adam = dynamic_cast<Adam*>(&optimizer);
        if (adam == nullptr)
            throw std::runtime_error(
                "Optimizer type does not match Adam.");

        const float beta1 = read_value<float>(in);
        const float beta2 = read_value<float>(in);
        const float epsilon = read_value<float>(in);
        const float weight_decay = read_value<float>(in);

        AdamState state = read_adam_state(in);

        adam->set_beta1(beta1);
        adam->set_beta2(beta2);
        adam->set_epsilon(epsilon);
        adam->set_weight_decay(weight_decay);
        adam->set_state(state);
        break;
    }

    default:
        throw std::runtime_error("Unsupported optimizer type.");
    }
}

void validate_optimizer_state_matches_network(
    const Sequential& network,
    const OptimizerNetworkMetadata& metadata,
    const std::vector<Tensor>& weight_state,
    const std::vector<Tensor>& bias_state)
{
    if (metadata.layer_types.size() != network.size() ||
        metadata.negative_slopes.size() != network.size() ||
        weight_state.size() != network.size() ||
        bias_state.size() != network.size())
    {
        throw std::runtime_error(
            "Optimizer state does not match network layer count."
        );
    }

    for (std::size_t i = 0; i < network.size(); ++i)
    {
        if (metadata.layer_types[i] != network.layer_type(i))
        {
            throw std::runtime_error(
                "Optimizer state layer type does not match network."
            );
        }

        if (metadata.negative_slopes[i] != network.negative_slope(i))
        {
            throw std::runtime_error(
                "Optimizer state activation slope does not match network."
            );
        }

        if (weight_state[i].shape() != network.weights(i).shape())
        {
            throw std::runtime_error(
                "Optimizer weight state shape does not match network."
            );
        }

        if (bias_state[i].shape() != network.bias(i).shape())
        {
            throw std::runtime_error(
                "Optimizer bias state shape does not match network."
            );
        }
    }
}

void validate_momentum_state_matches_network(
    const Sequential& network,
    const MomentumState& state)
{
    if (!state.initialized)
        return;

    validate_optimizer_state_matches_network(
        network,
        state.network_metadata,
        state.weight_velocity,
        state.bias_velocity
    );
}

void validate_adam_state_matches_network(
    const Sequential& network,
    const AdamState& state)
{
    if (!state.initialized)
        return;

    validate_optimizer_state_matches_network(
        network,
        state.network_metadata,
        state.weight_m,
        state.bias_m
    );

    validate_optimizer_state_matches_network(
        network,
        state.network_metadata,
        state.weight_v,
        state.bias_v
    );
}

void validate_state(
    const Optimizer& optimizer,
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
void write_early_stopping(
    std::ostream& out,
    const TrainingHistory& history)
{
    const auto best_loss = history.best_validation_loss();
    const auto best_epoch = history.best_epoch();

    if (best_loss.has_value() != best_epoch.has_value())
    {
        throw std::invalid_argument(
            "Early stopping metadata is inconsistent."
        );
    }

    if (best_loss && !std::isfinite(*best_loss))
    {
        throw std::invalid_argument(
            "Best validation loss must be finite."
        );
    }

    if (best_epoch && *best_epoch == 0)
    {
        throw std::invalid_argument(
            "Best epoch must be greater than zero."
        );
    }

    const std::uint8_t has_result =
        best_loss.has_value() ? 1 : 0;

    write_value(out, has_result);

    if (has_result)
    {
        write_value(out, *best_loss);
        write_value(
            out,
            static_cast<std::uint64_t>(*best_epoch)
        );
    }

    write_value(
        out,
        static_cast<std::uint8_t>(
            history.stopped_early() ? 1 : 0
        )
    );
}

void read_early_stopping(
    std::istream& in,
    TrainingHistory& history)
{
    const std::uint8_t has_result =
        read_value<std::uint8_t>(in);

    if (has_result > 1)
    {
        throw std::runtime_error(
            "Invalid early stopping result flag."
        );
    }

    std::optional<float> best_loss;
    std::optional<std::size_t> best_epoch;

    if (has_result)
    {
        const float loss = read_value<float>(in);
        const std::uint64_t epoch =
            read_value<std::uint64_t>(in);

        if (!std::isfinite(loss) ||
            epoch == 0 ||
            epoch > std::numeric_limits<std::size_t>::max())
        {
            throw std::runtime_error(
                "Invalid early stopping metadata in checkpoint."
            );
        }

        best_loss = loss;
        best_epoch = static_cast<std::size_t>(epoch);
    }

    const std::uint8_t stopped =
        read_value<std::uint8_t>(in);

    if (stopped > 1)
    {
        throw std::runtime_error(
            "Invalid early stopping flag in checkpoint."
        );
    }

    if (best_loss)
    {
        history.set_early_stopping_result(
            *best_loss,
            *best_epoch,
            stopped != 0
        );
    }
    else if (stopped)
    {
        throw std::runtime_error(
            "Early stopping flag has no associated result."
        );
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

template <typename ConcreteOptimizer>
void load_checkpoint_transactionally(
    std::istream& file,
    Sequential& network,
    ConcreteOptimizer& target_optimizer,
    TrainingState& target_state,
    TrainingHistory& target_history,
    float learning_rate,
    std::uint64_t completed_epochs,
    std::uint64_t batch_size,
    TrainingMode mode,
    std::uint32_t version)
{
    // Werk uitsluitend met tijdelijke kopieën.
    Sequential staged_network = network;
    ConcreteOptimizer staged_optimizer = target_optimizer;

    staged_optimizer.set_learning_rate(learning_rate);

    // Versie 4 en 5 bevatten optimizerconfiguratie en interne state.
    if (version >= 4)
    {
        read_optimizer_payload(file, staged_optimizer);
    }
    else
    {
        // Oude checkpoints bevatten geen optimizer-state.
        // Reset daarom eventuele state uit de bestaande optimizer.
        if constexpr (
            std::is_same_v<ConcreteOptimizer, Momentum> ||
            std::is_same_v<ConcreteOptimizer, Adam>
        )
        {
            staged_optimizer.reset();
        }
    }

    // Lees de historie volgens de indeling van de bestandsversie.
    const std::uint64_t training_history_size =
        read_value<std::uint64_t>(file);

    std::uint64_t validation_history_size = 0;

    if (version >= 3)
    {
        validation_history_size =
            read_value<std::uint64_t>(file);
    }

    if (training_history_size > MAX_HISTORY_ENTRIES ||
        validation_history_size >
            MAX_HISTORY_ENTRIES - training_history_size)
    {
        throw std::runtime_error(
            "Training history exceeds supported limit."
        );
    }

    auto training_losses =
        read_history(file, training_history_size);

    auto validation_losses =
        read_history(file, validation_history_size);

    TrainingHistory staged_history;

    staged_history.set_losses(std::move(training_losses));
    staged_history.set_validation_losses(
        std::move(validation_losses)
    );

    // Alleen versie 5 bevat early-stoppingresultaten.
    // Oudere versies behouden de standaardwaarden.
    if (version >= 5)
    {
        read_early_stopping(file, staged_history);
    }

    // Laad het model uitsluitend in het tijdelijke netwerk.
    ModelSerializer serializer;
    serializer.load(staged_network, file);

    // Controleer of de optimizer-state bij het herstelde netwerk past.
    if constexpr (std::is_same_v<ConcreteOptimizer, Momentum>)
    {
        validate_momentum_state_matches_network(
            staged_network,
            staged_optimizer.get_state()
        );
    }
    else if constexpr (std::is_same_v<ConcreteOptimizer, Adam>)
    {
        validate_adam_state_matches_network(
            staged_network,
            staged_optimizer.get_state()
        );
    }

    // Alle lees- en validatiestappen zijn geslaagd.
    // Vanaf hier voeren we alleen de voorbereide commits uit.
    target_optimizer = std::move(staged_optimizer);
    network.swap(staged_network);

    target_state.completed_epochs =
        static_cast<std::size_t>(completed_epochs);

    target_state.batch_size =
        static_cast<std::size_t>(batch_size);

    target_state.mode = mode;

    target_history = std::move(staged_history);
}

std::filesystem::path make_temporary_path(
    const std::filesystem::path& target)
{
    static std::atomic<std::uint64_t> counter{0};

    const auto timestamp =
        std::chrono::steady_clock::now()
        .time_since_epoch()
        .count();

    for (int attempt = 0; attempt < 100; ++attempt)
    {
        auto temporary = target;

        temporary +=
            ".tmp." +
            std::to_string(timestamp) +
            "." +
            std::to_string(counter.fetch_add(1));

        if (!std::filesystem::exists(temporary))
            return temporary;
    }

    throw std::runtime_error(
        "Could not create a unique temporary checkpoint filename."
    );
}

void replace_checkpoint_file(
    const std::filesystem::path& temporary,
    const std::filesystem::path& target)
{
#ifdef _WIN32
    // Vervang het doelbestand via een rename op hetzelfde volume.
    if (!MoveFileExW(
        temporary.c_str(),
        target.c_str(),
        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    {
        const DWORD error = GetLastError();

        throw std::runtime_error(
            "Could not replace training checkpoint. Windows error: " +
            std::to_string(error)
        );
    }
#else
    std::error_code error;

    std::filesystem::rename(
        temporary,
        target,
        error
    );

    if (error)
    {
        throw std::runtime_error(
            "Could not replace training checkpoint: " +
            error.message()
        );
    }
#endif
}

} // namespace

void TrainingCheckpoint::save(
    const Sequential& network,
    const Optimizer& optimizer,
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

void TrainingCheckpoint::load(
    Sequential& network,
    Optimizer& optimizer,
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
void TrainingCheckpoint::save(
    const Sequential& network,
    const Optimizer& optimizer,
    const TrainingState& state,
    const TrainingHistory& history,
    const std::string& filename
) const
{
    validate_state(optimizer, state, history);

    if (const auto* momentum =
        dynamic_cast<const Momentum*>(&optimizer))
    {
        validate_momentum_state_matches_network(
            network,
            momentum->get_state()
        );
    }
    else if (const auto* adam =
        dynamic_cast<const Adam*>(&optimizer))
    {
        validate_adam_state_matches_network(
            network,
            adam->get_state()
        );
    }

    const std::filesystem::path target_path(filename);
    const std::filesystem::path temporary_path =
        make_temporary_path(target_path);

    try
    {
        {
            std::ofstream file(
                temporary_path,
                std::ios::binary | std::ios::trunc
            );

            if (!file)
            {
                throw std::runtime_error(
                    "Could not open temporary training checkpoint for writing."
                );
            }

            file.write(MAGIC, sizeof(MAGIC));

            if (!file)
            {
                throw std::runtime_error(
                    "Failed to write training checkpoint header."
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

            // v4: optimizerconfiguratie en interne state.
            write_optimizer_payload(file, optimizer);

            write_value(file, training_history_size);
            write_value(file, validation_history_size);

            for (float loss : history.training_losses())
            {
                write_value(file, loss);
            }

            for (float loss : history.validation_losses())
            {
                write_value(file, loss);
            }

            // v5: early-stoppingresultaten.
            write_early_stopping(file, history);

            // Modeldata blijft het laatste onderdeel.
            ModelSerializer serializer;
            serializer.save(network, file);

            file.flush();

            if (!file)
            {
                throw std::runtime_error(
                    "Failed to finish writing temporary training checkpoint."
                );
            }

            file.close();

            if (file.fail())
            {
                throw std::runtime_error(
                    "Failed to close temporary training checkpoint."
                );
            }
        }

        // Pas als het volledige tijdelijke bestand klaar is,
        // vervangen we het bestaande checkpoint.
        replace_checkpoint_file(
            temporary_path,
            target_path
        );
    }
    catch (...)
    {
        // Verwijder het tijdelijke bestand bij iedere fout.
        std::error_code cleanup_error;

        std::filesystem::remove(
            temporary_path,
            cleanup_error
        );

        throw;
    }
}


void TrainingCheckpoint::load(
    Sequential& network,
    Optimizer& optimizer,
    TrainingState& state,
    TrainingHistory& history,
    const std::string& filename
) const
{
    std::ifstream file(
        filename,
        std::ios::binary
    );

    if (!file)
    {
        throw std::runtime_error(
            "Could not open training checkpoint for reading."
        );
    }

    char magic[sizeof(MAGIC)]{};

    file.read(magic, sizeof(magic));

    if (!file ||
        std::memcmp(magic, MAGIC, sizeof(MAGIC)) != 0)
    {
        throw std::runtime_error(
            "Invalid training checkpoint header."
        );
    }

    const std::uint32_t version =
        read_value<std::uint32_t>(file);

    if (version < OLDEST_FORMAT_VERSION ||
        version > FORMAT_VERSION)
    {
        throw std::runtime_error(
            "Unsupported training checkpoint version."
        );
    }

    const std::uint64_t completed_epochs =
        read_value<std::uint64_t>(file);

    const float learning_rate =
        read_value<float>(file);

    const std::uint64_t batch_size =
        read_value<std::uint64_t>(file);

    const std::uint8_t mode_value =
        read_value<std::uint8_t>(file);

    if (completed_epochs >
            std::numeric_limits<std::size_t>::max() ||
        batch_size >
            std::numeric_limits<std::size_t>::max())
    {
        throw std::runtime_error(
            "Training checkpoint values exceed supported limits."
        );
    }

    if (!std::isfinite(learning_rate) ||
        learning_rate <= 0.0f)
    {
        throw std::runtime_error(
            "Invalid learning rate in training checkpoint."
        );
    }

    if (batch_size == 0)
    {
        throw std::runtime_error(
            "Invalid batch size in training checkpoint."
        );
    }

    if (mode_value >
        static_cast<std::uint8_t>(TrainingMode::MiniBatch))
    {
        throw std::runtime_error(
            "Invalid training mode in training checkpoint."
        );
    }

    const TrainingMode mode =
        static_cast<TrainingMode>(mode_value);

    if (mode == TrainingMode::Online && batch_size != 1)
    {
        throw std::runtime_error(
            "Online training checkpoint must have batch size 1."
        );
    }

    // Bepaal het concrete optimizer-type.
    // De helper maakt vervolgens een tijdelijke kopie.
    if (auto* gd = dynamic_cast<GradientDescent*>(&optimizer))
    {
        load_checkpoint_transactionally(
            file,
            network,
            *gd,
            state,
            history,
            learning_rate,
            completed_epochs,
            batch_size,
            mode,
            version
        );
    }
    else if (auto* momentum = dynamic_cast<Momentum*>(&optimizer))
    {
        load_checkpoint_transactionally(
            file,
            network,
            *momentum,
            state,
            history,
            learning_rate,
            completed_epochs,
            batch_size,
            mode,
            version
        );
    }
    else if (auto* adam = dynamic_cast<Adam*>(&optimizer))
    {
        load_checkpoint_transactionally(
            file,
            network,
            *adam,
            state,
            history,
            learning_rate,
            completed_epochs,
            batch_size,
            mode,
            version
        );
    }
    else
    {
        throw std::runtime_error(
            "Unsupported optimizer type for training checkpoint."
        );
    }
}