//27-10-2026: Nog geen gebruik gemaakt van externe bibliotheken zoals Eigen en oneDNN.
// Later ook cuBLAS gaan gebruiken voor geoptimaliseerde lineaire algebra op NVIDIA-GPU's.

#include "demo/TensorDemo.h"

#include <exception>
#include <iostream>

int main()
{
    try {
        run_tensor_construction_demo();
        run_tensor_operations_demo();
        run_matrix_operations_demo();
    }
    catch (const std::exception& e) {
        std::cerr << "Demo mislukt: " << e.what() << '\n';
        return 1;
    }

    return 0;
}