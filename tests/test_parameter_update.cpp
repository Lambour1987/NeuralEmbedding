//16-12-2026


//16-12-2026

#include "ParameterUpdate.h"

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

void test_valid_parameter_update()
{
    Tensor value({1.0f, 2.0f, 3.0f}, {3});

    ParameterUpdate update{
        "embedding.weights",
        value
    };

    assert(update.name == "embedding.weights");
    assert(update.value.shape() == std::vector<std::size_t>{3});
    assert(update.value.data() == value.data());
}

int main()
{
    test_valid_parameter_update();

    std::cout << "All ParameterUpdate tests passed!\n";

    return 0;
}
