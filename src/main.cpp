//27-10-2026: Nog geen gebruik gemaakt van externe bibliotheken zoals 'Eigen' en 'oneDNN'
// Later ook'cuBLAS' gaan gebruiken: geoptimaliseerde lineaire algebra voor NVIDIA-GPU's

#include <cstddef>
#include <exception>
#include <iostream>
#include <utility>
#include <vector>
#include <cassert>
#include <stdexcept>

#include "Tensor.h"
#include "TensorOps.h"

void print_tensor_info(const Tensor& tensor)
{
    std::cout << "Shape:   ";

    for (const auto dim : tensor.shape()) {
        std::cout << dim << ' ';
    }

    std::cout << "\nStrides: ";

    for (const auto stride : tensor.strides()) {
        std::cout << stride << ' ';
    }

    std::cout << "\n";
}

void run_tensor_construction_demo()
{
    // 1D: een vector met 4 getallen
    Tensor a({10, 20, 30, 40}, {4});

    std::cout << "=== 1D Tensor ===\n";
    print_tensor_info(a);
    std::cout << "a.at({2}) = " << a.at({2}) << "\n\n";

    // 2D: 3 rijen, 4 kolommen
    Tensor b(
        {1, 2, 3, 4,
         5, 6, 7, 8,
         9, 10, 11, 12},
        {3, 4}
    );

    std::cout << "=== 2D Tensor ===\n";
    print_tensor_info(b);
    std::cout << "b.at({1, 2}) = "
              << b.at({1, 2}) << "\n\n";

    // 3D: 2 blokken, 3 rijen, 4 kolommen
    std::vector<float> data(24);

    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(i + 1);
    }

    Tensor c(std::move(data), {2, 3, 4});

    std::cout << "=== 3D Tensor ===\n";
    print_tensor_info(c);
    std::cout << "c.at({1, 2, 3}) = "
              << c.at({1, 2, 3}) << "\n\n";

    // Ongeldige index: moet een exception geven
    std::cout << "=== Grenscontrole ===\n";

    try {
        std::cout << c.at({2, 0, 0}) << '\n';
    }
    catch (const std::out_of_range& e) {
        std::cout << "Correct afgevangen: "
                  << e.what() << '\n';
    }
}


void run_tensor_operations_demo()
{
    Tensor x({1, 2, 3, 4}, {2, 2});
    Tensor y({10, 20, 30, 40}, {2, 2});

    std::cout << "\n=== Tensor Addition ===\n";

    Tensor sum = add(x, y);

    std::cout << "sum.at({0, 0}) = "
              << sum.at({0, 0}) << '\n';
    std::cout << "sum.at({1, 1}) = "
              << sum.at({1, 1}) << '\n';

    std::cout << "\n=== Tensor Subtraction ===\n";

    Tensor difference = subtract(y, x);

    std::cout << "difference.at({0, 0}) = "
              << difference.at({0, 0}) << '\n';

    std::cout << "\n=== Element-wise Multiply ===\n";

    Tensor product = multiply(x, y);

    std::cout << "product.at({0, 0}) = "
              << product.at({0, 0}) << '\n';
    std::cout << "product.at({1, 1}) = "
              << product.at({1, 1}) << '\n';

    std::cout << "\n=== Shape validatie ===\n";

    try {
        Tensor p({1, 2, 3, 4}, {2, 2});
        Tensor q({10, 20, 30}, {3});

        Tensor invalidResult = add(p, q);

        std::cout << "Onverwacht resultaat!\n";
    }
    catch (const std::invalid_argument& e) {
        std::cout << "Correct afgevangen: "
                  << e.what() << '\n';
    }
}


void run_matrix_operations_demo()
{
    std::cout << "\n=== Matrix Multiplication ===\n";

    Tensor a(
        {1, 2, 3,
         4, 5, 6},
        {2, 3}
    );

    Tensor b(
        {7, 8,
         9, 10,
         11, 12},
        {3, 2}
    );

    Tensor result = matmul(a, b);

    std::cout << "Result shape: {"
              << result.shape()[0] << ", "
              << result.shape()[1] << "}\n";

    for (std::size_t i = 0; i < result.shape()[0]; ++i) {
        for (std::size_t j = 0; j < result.shape()[1]; ++j) {
            std::cout << result.at({i, j}) << " ";
        }
        std::cout << '\n';
    }

    std::cout << "\n=== Matmul Edge Cases ===\n";

    // Ongeldige dimensies
    Tensor testA(
        {1, 2, 3,
         4, 5, 6},
        {2, 3}
    );

    Tensor testB(
        {1, 2,
         3, 4},
        {2, 2}
    );

    bool invalidDimensionsCaught = false;

    try {
        Tensor invalidResult = matmul(testA, testB);
    }
    catch (const std::invalid_argument& e) {
        invalidDimensionsCaught = true;
        std::cout << "Ongeldige dimensies correct afgewezen: "
                  << e.what() << '\n';
    }

    assert(invalidDimensionsCaught);

    // Een rij maal een kolom
    Tensor row({2, 3, 4}, {1, 3});
    Tensor col({5, 6, 7}, {3, 1});

    Tensor scalarResult = matmul(row, col);

    assert(scalarResult.shape() ==
        std::vector<std::size_t>({1, 1}));
    assert(scalarResult.at({0, 0}) == 56.0f);

    std::cout << "1x3 maal 3x1: OK\n";

    // Een 3D-tensor moet worden afgewezen
    Tensor threeD({1, 2, 3, 4}, {1, 2, 2});

    bool non2DCaught = false;

    try {
        Tensor invalidResult = matmul(threeD, row);
    }
    catch (const std::invalid_argument& e) {
        non2DCaught = true;
        std::cout << "3D-input correct afgewezen: "
                  << e.what() << '\n';
    }

    assert(non2DCaught);

    std::cout << "\n=== Transpose ===\n";

    Tensor matrix(
        {1, 2, 3, 4, 5, 6},
        {2, 3}
    );

    Tensor transposed = transpose(matrix);

    print_tensor_info(transposed);

    for (float value : transposed.data()) {
        std::cout << value << " ";
    }

    std::cout << '\n';
}


int main()
{
    try {
        run_tensor_construction_demo();
        run_tensor_operations_demo();
        run_matrix_operations_demo();

    }
    catch (const std::exception& e) {
        std::cerr << "Test mislukt: " << e.what() << '\n';
        return 1;
    }

    return 0;
}

