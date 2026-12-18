//27-10-20: Gemaakt: Testen vooradd/ substract/ multiply/ matmul en transpose


#include "Tensor.h"
#include "TensorOps.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>


namespace
{
    int testsPassed = 0;
    int testsFailed = 0;

    void check(bool condition, const std::string& name)
    {
        if (condition)
        {
            ++testsPassed;
            std::cout << "[PASS] " << name << '\n';
        }
        else
        {
            ++testsFailed;
            std::cout << "[FAIL] " << name << '\n';
        }
    }

    bool approximatelyEqual(float a, float b)
    {
        return std::abs(a - b) < 0.0001f;
    }

    void testAdd()
    {
        Tensor a({1, 2, 3, 4}, {2, 2});
        Tensor b({10, 20, 30, 40}, {2, 2});

        Tensor result = add(a, b);

        check(result.data() == std::vector<float>{11, 22, 33, 44},
              "add calculates correct values");

        bool caught = false;

        try
        {
            Tensor wrongShape({1, 2}, {2});
            (void)add(a, wrongShape);
        }
        catch (const std::invalid_argument&)
        {
            caught = true;
        }

        check(caught, "add rejects different shapes");
    }

    
    void testSubtract()
    {
        Tensor a({10, 20, 30, 40}, {2, 2});
        Tensor b({1, 2, 3, 4}, {2, 2});

        Tensor result = subtract(a, b);

        check(result.data() == std::vector<float>{9, 18, 27, 36},
            "subtract calculates correct values");

        bool caught = false;

        try
        {
            Tensor wrongShape({1, 2}, {2});
            (void)subtract(a, wrongShape);
        }
        catch (const std::invalid_argument&)
        {
            caught = true;
        }

        check(caught, "subtract rejects different shapes");
    }


        
    void testMultiply()
    {
        Tensor a({1, 2, 3, 4}, {2, 2});
        Tensor b({5, 6, 7, 8}, {2, 2});

        Tensor result = multiply(a, b);

        check(result.data() == std::vector<float>{5, 12, 21, 32},
            "multiply calculates element-wise products");

        bool caught = false;

        try
        {
            Tensor wrongShape({1, 2, 3}, {3});
            (void)multiply(a, wrongShape);
        }
        catch (const std::invalid_argument&)
        {
            caught = true;
        }

        check(caught, "multiply rejects different shapes");
    }


    void testMatmul()
    {
        Tensor a({1, 2, 3, 4, 5, 6}, {2, 3});
        Tensor b({7, 8, 9, 10, 11, 12}, {3, 2});

        Tensor result = matmul(a, b);

        check(result.shape() == std::vector<std::size_t>{2, 2},
              "matmul returns correct shape");

        check(result.data() == std::vector<float>{58, 64, 139, 154},
              "matmul calculates correct values");

        bool caught = false;

        try
        {
            Tensor wrongShape({1, 2, 3, 4}, {2, 2});
            (void)matmul(a, wrongShape);
        }
        catch (const std::invalid_argument&)
        {
            caught = true;
        }

        check(caught, "matmul rejects incompatible dimensions");
    }



    void testTranspose()
    {
        Tensor a({1, 2, 3, 4, 5, 6}, {2, 3});

        Tensor result = transpose(a);

        check(result.shape() == std::vector<std::size_t>{3, 2},
              "transpose swaps dimensions");

        check(result.data() == std::vector<float>{1, 4, 2, 5, 3, 6},
              "transpose rearranges values correctly");

        bool caught = false;

        try
        {
            Tensor oneDimensional({1, 2, 3}, {3});
            (void)transpose(oneDimensional);
        }
        catch (const std::invalid_argument&)
        {
            caught = true;
        }

        check(caught, "transpose rejects non-2D tensors");
    }

    
    
    
    void testMatmulKnownValues()
    {
        Tensor a({1.0f, 2.0f,
                  3.0f, 4.0f}, {2, 2});

        Tensor b({5.0f, 6.0f,
                  7.0f, 8.0f}, {2, 2});

        Tensor result = matmul(a, b);

        check(result.shape() == std::vector<std::size_t>{2, 2},
              "matmul result has correct shape");

        check(result.at({0, 0}) == 19.0f,
              "matmul calculates top-left value");

        check(result.at({0, 1}) == 22.0f,
              "matmul calculates top-right value");

        check(result.at({1, 0}) == 43.0f,
              "matmul calculates bottom-left value");

        check(result.at({1, 1}) == 50.0f,
              "matmul calculates bottom-right value");
    }

    void testCosineSimilarity()
    {
        Tensor a({1.0f, 0.0f}, {2});
        Tensor b({1.0f, 0.0f}, {2});

        check(
            approximatelyEqual(cosine_similarity(a, b), 1.0f),
            "cosine similarity returns 1 for identical vectors"
        );

        Tensor c({0.0f, 1.0f}, {2});

        check(
            approximatelyEqual(cosine_similarity(a, c), 0.0f),
            "cosine similarity returns 0 for orthogonal vectors"
        );

        Tensor d({-1.0f, 0.0f}, {2});

        check(
            approximatelyEqual(cosine_similarity(a, d), -1.0f),
            "cosine similarity returns -1 for opposite vectors"
        );

        Tensor e({2.0f, 0.0f}, {2});

        check(
            approximatelyEqual(cosine_similarity(a, e), 1.0f),
            "cosine similarity handles different vector magnitudes"
        );

        bool caught = false;

        try
        {
            Tensor zero({0.0f, 0.0f}, {2});
            (void)cosine_similarity(a, zero);
        }
        catch (const std::invalid_argument&)
        {
            caught = true;
        }

        check(caught, "cosine similarity rejects zero vectors");

        caught = false;

        try
        {
            Tensor wrongSize({1.0f, 2.0f, 3.0f}, {3});
            (void)cosine_similarity(a, wrongSize);
        }
        catch (const std::invalid_argument&)
        {
            caught = true;
        }

        check(caught, "cosine similarity rejects different vector sizes");

        caught = false;

        try
        {
            Tensor matrix({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
            (void)cosine_similarity(matrix, matrix);
        }
        catch (const std::invalid_argument&)
        {
            caught = true;
        }

        check(caught, "cosine similarity rejects matrices");
    }
}

int main()
{
    std::cout << "=== Tensor operation tests ===\n";

    testAdd();
    testSubtract();
    testMultiply();
    testMatmul();
    testTranspose();
    testMatmulKnownValues();
    testCosineSimilarity();

    std::cout << "\nPassed: " << testsPassed
              << " | Failed: " << testsFailed << '\n';

    return testsFailed == 0 ? 0 : 1;
}
