// 30-12-2026


#include "GRUEncoder.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

namespace
{
    void check(bool condition, const std::string& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    void check_tensor_equal(
        const Tensor& first,
        const Tensor& second,
        const std::string& message
    )
    {
        check(first.shape() == second.shape(), message);

        for (std::size_t i = 0; i < first.size(); ++i)
        {
            check(
                first.data()[i] == second.data()[i],
                message
            );
        }
    }

    void test_constructor_accepts_valid_hidden_size()
    {
        GRUEncoder encoder(8);

        check(
            encoder.parameters().size() == 9,
            "GRU should expose exactly nine parameters."
        );
    }

    void test_constructor_rejects_zero_hidden_size()
    {
        bool threw = false;

        try
        {
            GRUEncoder encoder(0);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(
            threw,
            "GRU should reject a hidden size of zero."
        );
    }

    void test_parameter_shapes()
    {
        GRUEncoder encoder(8);

        const auto parameters = encoder.parameters();

        check(
            parameters.size() == 9,
            "GRU should expose nine parameters."
        );

        for (const Parameter* parameter : parameters)
        {
            check(parameter != nullptr, "Parameter should not be null.");

            parameter->validate();

            if (parameter->name.find("bias") != std::string::npos)
            {
                check(
                    parameter->value->shape() ==
                        std::vector<std::size_t>{8},
                    "GRU bias should have shape [8]."
                );
            }
            else
            {
                check(
                    parameter->value->shape() ==
                        std::vector<std::size_t>{8, 8},
                    "GRU weight should have shape [8, 8]."
                );
            }
        }
    }

    void test_gradients_start_at_zero()
    {
        GRUEncoder encoder(8);

        for (const Parameter* parameter : encoder.parameters())
        {
            for (float gradient : parameter->gradient->data())
            {
                check(
                    gradient == 0.0f,
                    "GRU gradients should initially be zero."
                );
            }
        }
    }

    void test_same_seed_produces_same_weights()
    {
        GRUEncoder first(8, 42);
        GRUEncoder second(8, 42);

        const auto first_parameters = first.parameters();
        const auto second_parameters = second.parameters();

        check(
            first_parameters.size() == second_parameters.size(),
            "Parameter counts should match."
        );

        for (std::size_t i = 0; i < first_parameters.size(); ++i)
        {
            check_tensor_equal(
                *first_parameters[i]->value,
                *second_parameters[i]->value,
                "Same seed should produce identical weights."
            );
        }
    }

    void test_different_seeds_produce_different_weights()
    {
        GRUEncoder first(8, 42);
        GRUEncoder second(8, 43);

        const auto first_parameters = first.parameters();
        const auto second_parameters = second.parameters();

        bool different = false;

        for (std::size_t i = 0; i < first_parameters.size(); ++i)
        {
            if (first_parameters[i]->value->data() !=
                second_parameters[i]->value->data())
            {
                different = true;
                break;
            }
        }

        check(
            different,
            "Different seeds should produce different weights."
        );
    }
}

    void test_forward_returns_correct_embedding_shape()
    {
        GRUEncoder encoder(8);

        Tensor input(
            std::vector<float>(3 * 8, 0.5f),
            {3, 8}
        );

        Tensor output = encoder.forward(input, {1, 2, 3});

        check(
            output.shape() == std::vector<std::size_t>{8},
            "GRU forward should return an embedding with shape [8]."
        );

        for (float value : output.data())
        {
            check(
                std::isfinite(value),
                "GRU output should contain only finite values."
            );
        }
    }

    void test_forward_ignores_padding_tokens()
    {
        GRUEncoder encoder(8);

        Tensor input_with_padding(
            {
                0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f,
                9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f,
                0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f
            },
            {3, 8}
        );

        Tensor input_without_padding(
            {
                0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f,
                0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f
            },
            {2, 8}
        );

        Tensor output_with_padding =
            encoder.forward(input_with_padding, {1, 0, 2});

        Tensor output_without_padding =
            encoder.forward(input_without_padding, {1, 2});

        check_tensor_equal(
            output_with_padding,
            output_without_padding,
            "GRU should ignore padding tokens."
        );
    }

    void test_forward_rejects_all_padding_tokens()
    {
        GRUEncoder encoder(8);

        Tensor input(
            std::vector<float>(2 * 8, 0.5f),
            {2, 8}
        );

        bool threw = false;

        try
        {
            encoder.forward(input, {0, 0});
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(
            threw,
            "GRU should reject sequences containing only padding."
        );
    }

    void test_forward_rejects_wrong_input_dimension()
    {
        GRUEncoder encoder(8);

        Tensor input(
            std::vector<float>(3 * 4, 0.5f),
            {3, 4}
        );

        bool threw = false;

        try
        {
            encoder.forward(input, {1, 2, 3});
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(
            threw,
            "GRU should reject an incorrect input dimension."
        );
    }

    void test_forward_rejects_mismatched_token_ids()
    {
        GRUEncoder encoder(8);

        Tensor input(
            std::vector<float>(3 * 8, 0.5f),
            {3, 8}
        );

        bool threw = false;

        try
        {
            encoder.forward(input, {1, 2});
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(
            threw,
            "GRU should reject mismatched token ID counts."
        );
    }

    void test_forward_rejects_non_finite_input()
    {
        GRUEncoder encoder(8);

        std::vector<float> values(2 * 8, 0.5f);
        values[3] = std::numeric_limits<float>::infinity();

        Tensor input(std::move(values), {2, 8});

        bool threw = false;

        try
        {
            encoder.forward(input, {1, 2});
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }

        check(
            threw,
            "GRU should reject non-finite input values."
        );
    }

void test_backward_requires_forward()
{
    GRUEncoder encoder(8);

    Tensor gradient(
        std::vector<float>(8, 0.1f),
        {8}
    );

    bool threw = false;

    try
    {
        encoder.backward(gradient);
    }
    catch (const std::logic_error&)
    {
        threw = true;
    }

    check(
        threw,
        "GRU backward should require a successful forward pass."
    );
}

void test_backward_rejects_wrong_gradient_shape()
{
    GRUEncoder encoder(8);

    Tensor input(
        std::vector<float>(2 * 8, 0.5f),
        {2, 8}
    );

    encoder.forward(input, {1, 2});

    Tensor gradient(
        std::vector<float>(7, 0.1f),
        {7}
    );

    bool threw = false;

    try
    {
        encoder.backward(gradient);
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    check(
        threw,
        "GRU backward should reject an incorrect gradient shape."
    );
}

void test_backward_returns_input_gradients()
{
    GRUEncoder encoder(8);

    Tensor input(
        {
            0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f,
            0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f
        },
        {2, 8}
    );

    encoder.forward(input, {1, 2});

    Tensor gradient(
        std::vector<float>(8, 0.25f),
        {8}
    );

    Tensor input_gradients = encoder.backward(gradient);

    check(
        input_gradients.shape() == std::vector<std::size_t>{2, 8},
        "GRU backward should return gradients matching the input shape."
    );

    for (float value : input_gradients.data())
    {
        check(
            std::isfinite(value),
            "GRU input gradients should be finite."
        );
    }
}

void test_backward_returns_zero_gradient_for_padding()
{
    GRUEncoder encoder(8);

    Tensor input(
        {
            0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f,
            9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f,
            0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f
        },
        {3, 8}
    );

    encoder.forward(input, {1, 0, 2});

    Tensor gradient(
        std::vector<float>(8, 0.25f),
        {8}
    );

    Tensor input_gradients = encoder.backward(gradient);

    for (std::size_t i = 8; i < 16; ++i)
    {
        check(
            input_gradients.data()[i] == 0.0f,
            "GRU should return zero input gradients for padding tokens."
        );
    }
}


void test_candidate_input_weight_gradient_matches_finite_difference()
{
    GRUEncoder encoder(2, 42);

    Tensor input(
        {
            0.2f, -0.3f,
            0.4f,  0.1f
        },
        {2, 2}
    );

    Tensor sentence_gradient(
        {0.7f, -0.4f},
        {2}
    );

    encoder.forward(input, {1, 2});
    encoder.backward(sentence_gradient);

    Parameter* candidate_parameter = nullptr;

    for (Parameter* parameter : encoder.parameters())
    {
        if (parameter->name == "gru.candidate.input_weights")
        {
            candidate_parameter = parameter;
            break;
        }
    }

    check(
        candidate_parameter != nullptr,
        "Candidate input weights parameter should exist."
    );

    const std::size_t index = 0;
    const float analytical_gradient =
        candidate_parameter->gradient->data()[index];

    const float original_weight =
        candidate_parameter->value->data()[index];

    const float epsilon = 0.001f;

    auto calculate_loss = [&]()
    {
        Tensor output = encoder.forward(input, {1, 2});

        float loss = 0.0f;

        for (std::size_t i = 0; i < output.size(); ++i)
        {
            loss += output.data()[i] * sentence_gradient.data()[i];
        }

        return loss;
    };

    std::vector<float> modified_weights =
        candidate_parameter->value->data();

    modified_weights[index] = original_weight + epsilon;

    *candidate_parameter->value = Tensor(
        modified_weights,
        {2, 2}
    );

    const float loss_plus = calculate_loss();

    modified_weights[index] = original_weight - epsilon;

    *candidate_parameter->value = Tensor(
        modified_weights,
        {2, 2}
    );

    const float loss_minus = calculate_loss();

    modified_weights[index] = original_weight;

    *candidate_parameter->value = Tensor(
        modified_weights,
        {2, 2}
    );

    const float numerical_gradient =
        (loss_plus - loss_minus) / (2.0f * epsilon);

    check(
        std::abs(analytical_gradient - numerical_gradient) < 0.002f,
        "Candidate input weight gradient should match finite differences."
    );
}


void test_reset_input_weight_gradient_matches_finite_difference()
{
    GRUEncoder encoder(2, 42);

    Tensor input(
        {0.2f, -0.3f, 0.4f, 0.1f},
        {2, 2}
    );

    Tensor sentence_gradient({0.7f, -0.4f}, {2});

    encoder.forward(input, {1, 2});
    encoder.backward(sentence_gradient);

    Parameter* parameter = nullptr;

    for (Parameter* item : encoder.parameters())
    {
        if (item->name == "gru.reset.input_weights")
        {
            parameter = item;
            break;
        }
    }

    check(parameter != nullptr, "Reset input weights should exist.");

    const std::size_t index = 0;
    const float analytical = parameter->gradient->data()[index];
    const float original = parameter->value->data()[index];
    const float epsilon = 0.001f;

    auto loss = [&]()
    {
        Tensor output = encoder.forward(input, {1, 2});
        float result = 0.0f;

        for (std::size_t i = 0; i < output.size(); ++i)
        {
            result += output.data()[i] * sentence_gradient.data()[i];
        }

        return result;
    };

    auto weights = parameter->value->data();

    weights[index] = original + epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float plus = loss();

    weights[index] = original - epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float minus = loss();

    weights[index] = original;
    *parameter->value = Tensor(weights, {2, 2});

    const float numerical = (plus - minus) / (2.0f * epsilon);

    check(
        std::abs(analytical - numerical) < 0.002f,
        "Reset input weight gradient should match finite differences."
    );
}

void test_update_input_weight_gradient_matches_finite_difference()
{
    GRUEncoder encoder(2, 42);

    Tensor input(
        {0.2f, -0.3f, 0.4f, 0.1f},
        {2, 2}
    );

    Tensor sentence_gradient({0.7f, -0.4f}, {2});

    encoder.forward(input, {1, 2});
    encoder.backward(sentence_gradient);

    Parameter* parameter = nullptr;

    for (Parameter* item : encoder.parameters())
    {
        if (item->name == "gru.update.input_weights")
        {
            parameter = item;
            break;
        }
    }

    check(parameter != nullptr, "Update input weights should exist.");

    const std::size_t index = 0;
    const float analytical = parameter->gradient->data()[index];
    const float original = parameter->value->data()[index];
    const float epsilon = 0.001f;

    auto loss = [&]()
    {
        Tensor output = encoder.forward(input, {1, 2});
        float result = 0.0f;

        for (std::size_t i = 0; i < output.size(); ++i)
        {
            result += output.data()[i] * sentence_gradient.data()[i];
        }

        return result;
    };

    auto weights = parameter->value->data();

    weights[index] = original + epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float plus = loss();

    weights[index] = original - epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float minus = loss();

    weights[index] = original;
    *parameter->value = Tensor(weights, {2, 2});

    const float numerical = (plus - minus) / (2.0f * epsilon);

    check(
        std::abs(analytical - numerical) < 0.002f,
        "Update input weight gradient should match finite differences."
    );
}


void test_candidate_recurrent_weight_gradient_matches_finite_difference()
{
    GRUEncoder encoder(2, 42);

    Tensor input({0.2f, -0.3f, 0.4f, 0.1f}, {2, 2});
    Tensor sentence_gradient({0.7f, -0.4f}, {2});

    encoder.forward(input, {1, 2});
    encoder.backward(sentence_gradient);

    Parameter* parameter = nullptr;

    for (Parameter* item : encoder.parameters())
    {
        if (item->name == "gru.candidate.recurrent_weights")
        {
            parameter = item;
            break;
        }
    }

    check(parameter != nullptr, "Candidate recurrent weights should exist.");

    const std::size_t index = 0;
    const float analytical = parameter->gradient->data()[index];
    const float original = parameter->value->data()[index];
    const float epsilon = 0.001f;

    auto loss = [&]()
    {
        Tensor output = encoder.forward(input, {1, 2});
        float result = 0.0f;

        for (std::size_t i = 0; i < output.size(); ++i)
            result += output.data()[i] * sentence_gradient.data()[i];

        return result;
    };

    auto weights = parameter->value->data();

    weights[index] = original + epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float plus = loss();

    weights[index] = original - epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float minus = loss();

    weights[index] = original;
    *parameter->value = Tensor(weights, {2, 2});

    const float numerical = (plus - minus) / (2.0f * epsilon);

    check(
        std::abs(analytical - numerical) < 0.002f,
        "Candidate recurrent weight gradient should match finite differences."
    );
}

void test_reset_recurrent_weight_gradient_matches_finite_difference()
{
    GRUEncoder encoder(2, 42);

    Tensor input({0.2f, -0.3f, 0.4f, 0.1f}, {2, 2});
    Tensor sentence_gradient({0.7f, -0.4f}, {2});

    encoder.forward(input, {1, 2});
    encoder.backward(sentence_gradient);

    Parameter* parameter = nullptr;

    for (Parameter* item : encoder.parameters())
    {
        if (item->name == "gru.reset.recurrent_weights")
        {
            parameter = item;
            break;
        }
    }

    check(parameter != nullptr, "Reset recurrent weights should exist.");

    const std::size_t index = 0;
    const float analytical = parameter->gradient->data()[index];
    const float original = parameter->value->data()[index];
    const float epsilon = 0.001f;

    auto loss = [&]()
    {
        Tensor output = encoder.forward(input, {1, 2});
        float result = 0.0f;

        for (std::size_t i = 0; i < output.size(); ++i)
            result += output.data()[i] * sentence_gradient.data()[i];

        return result;
    };

    auto weights = parameter->value->data();

    weights[index] = original + epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float plus = loss();

    weights[index] = original - epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float minus = loss();

    weights[index] = original;
    *parameter->value = Tensor(weights, {2, 2});

    const float numerical = (plus - minus) / (2.0f * epsilon);

    check(
        std::abs(analytical - numerical) < 0.002f,
        "Reset recurrent weight gradient should match finite differences."
    );
}

void test_update_recurrent_weight_gradient_matches_finite_difference()
{
    GRUEncoder encoder(2, 42);

    Tensor input({0.2f, -0.3f, 0.4f, 0.1f}, {2, 2});
    Tensor sentence_gradient({0.7f, -0.4f}, {2});

    encoder.forward(input, {1, 2});
    encoder.backward(sentence_gradient);

    Parameter* parameter = nullptr;

    for (Parameter* item : encoder.parameters())
    {
        if (item->name == "gru.update.recurrent_weights")
        {
            parameter = item;
            break;
        }
    }

    check(parameter != nullptr, "Update recurrent weights should exist.");

    const std::size_t index = 0;
    const float analytical = parameter->gradient->data()[index];
    const float original = parameter->value->data()[index];
    const float epsilon = 0.001f;

    auto loss = [&]()
    {
        Tensor output = encoder.forward(input, {1, 2});
        float result = 0.0f;

        for (std::size_t i = 0; i < output.size(); ++i)
            result += output.data()[i] * sentence_gradient.data()[i];

        return result;
    };

    auto weights = parameter->value->data();

    weights[index] = original + epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float plus = loss();

    weights[index] = original - epsilon;
    *parameter->value = Tensor(weights, {2, 2});
    const float minus = loss();

    weights[index] = original;
    *parameter->value = Tensor(weights, {2, 2});

    const float numerical = (plus - minus) / (2.0f * epsilon);

    check(
        std::abs(analytical - numerical) < 0.002f,
        "Update recurrent weight gradient should match finite differences."
    );
}


void test_input_gradient_matches_finite_difference()
{
    GRUEncoder encoder(2, 42);

    Tensor input({0.2f, -0.3f, 0.4f, 0.1f}, {2, 2});
    Tensor sentence_gradient({0.7f, -0.4f}, {2});

    encoder.forward(input, {1, 2});
    Tensor input_gradients = encoder.backward(sentence_gradient);

    const std::size_t index = 0;
    const float analytical = input_gradients.data()[index];
    const float original = input.data()[index];
    const float epsilon = 0.001f;

    auto loss = [&](float input_value)
    {
        auto values = input.data();
        values[index] = input_value;

        Tensor modified_input(values, {2, 2});
        Tensor output = encoder.forward(modified_input, {1, 2});

        float result = 0.0f;

        for (std::size_t i = 0; i < output.size(); ++i)
        {
            result += output.data()[i] * sentence_gradient.data()[i];
        }

        return result;
    };

    const float plus = loss(original + epsilon);
    const float minus = loss(original - epsilon);

    const float numerical = (plus - minus) / (2.0f * epsilon);

    check(
        std::abs(analytical - numerical) < 0.002f,
        "Input gradient should match finite differences."
    );
}


void test_apply_parameter_updates_accepts_all_parameters()
{
    GRUEncoder encoder(2, 42);

    std::vector<ParameterUpdate> updates;

    for (Parameter* parameter : encoder.parameters())
    {
        std::vector<float> values = parameter->value->data();

        for (float& value : values)
        {
            value += 0.1f;
        }

        updates.push_back({
            parameter->name,
            Tensor(values, parameter->value->shape())
        });
    }

    encoder.apply_parameter_updates(updates);

    for (Parameter* parameter : encoder.parameters())
    {
        for (float value : parameter->value->data())
        {
            check(
                std::isfinite(value),
                "Updated GRU parameters should remain finite."
            );
        }
    }
}

void test_apply_parameter_updates_rejects_missing_update()
{
    GRUEncoder encoder(2, 42);

    std::vector<ParameterUpdate> updates;

    for (Parameter* parameter : encoder.parameters())
    {
        updates.push_back({
            parameter->name,
            *parameter->value
        });
    }

    updates.pop_back();

    bool threw = false;

    try
    {
        encoder.apply_parameter_updates(updates);
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    check(threw, "Missing GRU parameter update should be rejected.");
}

void test_apply_parameter_updates_rejects_unknown_name()
{
    GRUEncoder encoder(2, 42);

    std::vector<ParameterUpdate> updates;

    for (Parameter* parameter : encoder.parameters())
    {
        updates.push_back({
            parameter->name,
            *parameter->value
        });
    }

    updates[0].name = "gru.unknown.parameter";

    bool threw = false;

    try
    {
        encoder.apply_parameter_updates(updates);
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    check(threw, "Unknown GRU parameter update should be rejected.");
}


void test_apply_parameter_updates_rejects_duplicate_name()
{
    GRUEncoder encoder(2, 42);

    std::vector<ParameterUpdate> updates;

    for (Parameter* parameter : encoder.parameters())
    {
        updates.push_back({
            parameter->name,
            *parameter->value
        });
    }

    updates.back().name = updates.front().name;

    bool threw = false;

    try
    {
        encoder.apply_parameter_updates(updates);
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    check(threw, "Duplicate GRU parameter update should be rejected.");
}

void test_apply_parameter_updates_is_transactional()
{
    GRUEncoder encoder(2, 42);

    std::vector<ParameterUpdate> updates;

    for (Parameter* parameter : encoder.parameters())
    {
        updates.push_back({
            parameter->name,
            *parameter->value
        });
    }

    std::vector<Tensor> original_values;

    for (Parameter* parameter : encoder.parameters())
    {
        original_values.push_back(*parameter->value);
    }

    updates.back().value = Tensor({1.0f}, {1});

    bool threw = false;

    try
    {
        encoder.apply_parameter_updates(updates);
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }

    check(threw, "Invalid GRU update should be rejected.");

    const auto parameters = encoder.parameters();

    for (std::size_t i = 0; i < parameters.size(); ++i)
    {
        check_tensor_equal(
            *parameters[i]->value,
            original_values[i],
            "Failed GRU update must not modify any parameter."
        );
    }
}


int main()
{
    try
    {
        test_constructor_accepts_valid_hidden_size();
        test_constructor_rejects_zero_hidden_size();
        test_parameter_shapes();
        test_gradients_start_at_zero();
        test_same_seed_produces_same_weights();
        test_different_seeds_produce_different_weights();
        test_forward_returns_correct_embedding_shape();
        test_forward_ignores_padding_tokens();
        test_forward_rejects_all_padding_tokens();
        test_forward_rejects_wrong_input_dimension();
        test_forward_rejects_mismatched_token_ids();
        test_forward_rejects_non_finite_input();
        test_backward_requires_forward();
        test_backward_rejects_wrong_gradient_shape();
        test_backward_returns_input_gradients();
        test_backward_returns_zero_gradient_for_padding();
        test_candidate_input_weight_gradient_matches_finite_difference();
        test_reset_input_weight_gradient_matches_finite_difference();
        test_update_input_weight_gradient_matches_finite_difference();
        test_candidate_recurrent_weight_gradient_matches_finite_difference();
        test_reset_recurrent_weight_gradient_matches_finite_difference();
        test_update_recurrent_weight_gradient_matches_finite_difference();
        test_input_gradient_matches_finite_difference();
        test_apply_parameter_updates_accepts_all_parameters();
        test_apply_parameter_updates_rejects_missing_update();
        test_apply_parameter_updates_rejects_unknown_name();
        test_apply_parameter_updates_rejects_duplicate_name();
        test_apply_parameter_updates_is_transactional();

        std::cout << "All GRUEncoder tests passed.\n";
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "GRUEncoder test failed: "
                  << exception.what() << '\n';
        return 1;
    }
}
