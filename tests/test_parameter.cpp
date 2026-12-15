//15-12-2026

#include "Parameter.h"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void test_valid_parameter()
{
    Tensor value({1.0f, 2.0f}, {2});
    Tensor gradient({0.1f, 0.2f}, {2});

    Parameter parameter{
        "embedding.weights",
        &value,
        &gradient
    };

    parameter.validate();
}

void test_empty_name()
{
    Tensor value({1.0f, 2.0f}, {2});
    Tensor gradient({0.1f, 0.2f}, {2});

    Parameter parameter{
        "",
        &value,
        &gradient
    };

    bool thrown = false;

    try {
        parameter.validate();
    }
    catch (const std::invalid_argument&) {
        thrown = true;
    }

    assert(thrown);
}

void test_null_value()
{
    Tensor gradient({0.1f, 0.2f}, {2});

    Parameter parameter{
        "embedding.weights",
        nullptr,
        &gradient
    };

    bool thrown = false;

    try {
        parameter.validate();
    }
    catch (const std::invalid_argument&) {
        thrown = true;
    }

    assert(thrown);
}

void test_null_gradient()
{
    Tensor value({1.0f, 2.0f}, {2});

    Parameter parameter{
        "embedding.weights",
        &value,
        nullptr
    };

    bool thrown = false;

    try {
        parameter.validate();
    }
    catch (const std::invalid_argument&) {
        thrown = true;
    }

    assert(thrown);
}

void test_mismatched_shapes()
{
    Tensor value({1.0f, 2.0f}, {2});
    Tensor gradient({0.1f, 0.2f, 0.3f}, {3});

    Parameter parameter{
        "embedding.weights",
        &value,
        &gradient
    };

    bool thrown = false;

    try {
        parameter.validate();
    }
    catch (const std::invalid_argument&) {
        thrown = true;
    }

    assert(thrown);
}

int main()
{
    test_valid_parameter();
    test_empty_name();
    test_null_value();
    test_null_gradient();
    test_mismatched_shapes();

    std::cout << "All Parameter tests passed!\n";

    return 0;
}