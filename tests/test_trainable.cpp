//15-12-2026

#include "Trainable.h"

#include <cassert>
#include <iostream>
#include <vector>

class TestTrainable : public Trainable {
public:
    TestTrainable()
        : weights_({1.0f, 2.0f}, {2}),
          gradients_({0.1f, 0.2f}, {2})
    {
        parameters_.push_back({
            "test.weights",
            &weights_,
            &gradients_
        });
    }

    std::vector<Parameter*> parameters() override
    {
        std::vector<Parameter*> result;
        result.reserve(parameters_.size());

        for (Parameter& parameter : parameters_) {
            result.push_back(&parameter);
        }

        return result;
    }

private:
    Tensor weights_;
    Tensor gradients_;
    std::vector<Parameter> parameters_;
};

void test_trainable_parameters()
{
    TestTrainable model;

    const auto parameters = model.parameters();

    assert(parameters.size() == 1);
    assert(parameters[0] != nullptr);

    parameters[0]->validate();

    assert(parameters[0]->name == "test.weights");
    assert(parameters[0]->value->data()[0] == 1.0f);
    assert(parameters[0]->gradient->data()[1] == 0.2f);
}

int main()
{
    test_trainable_parameters();

    std::cout << "All Trainable tests passed!\n";

    return 0;
}