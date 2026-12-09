
cmake_minimum_required(VERSION 3.20)

project(NeuralEmbedding LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Neural Network Engine library
add_library(neural_engine STATIC
    src/ModelSerializer.cpp
    src/TrainingCheckpoint.cpp
)

target_include_directories(neural_engine
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_features(neural_engine
    PUBLIC
    cxx_std_20
)

# Demo executable
add_executable(NeuralEmbedding
    src/main.cpp
    src/demo/TensorDemo.cpp
)

# Matrix multiplication benchmark
add_executable(benchmark_matmul
    benchmarks/benchmark_matmul.cpp
)

target_include_directories(benchmark_matmul PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

# Tensor unit tests
add_executable(test_tensor
    tests/test_tensor.cpp
)

# Tensor operation tests
add_executable(test_tensor_ops
    tests/test_tensor_ops.cpp
)

# Header files
target_include_directories(NeuralEmbedding PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_include_directories(test_tensor PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_include_directories(test_tensor_ops PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

# Compiler warnings
if(MSVC)
    target_compile_options(NeuralEmbedding PRIVATE /W4)
    target_compile_options(test_tensor PRIVATE /W4)
    target_compile_options(test_tensor_ops PRIVATE /W4)
    target_compile_options(benchmark_matmul PRIVATE /W4)
else()
    target_compile_options(NeuralEmbedding PRIVATE
        -Wall -Wextra -Wpedantic
    )
    target_compile_options(test_tensor PRIVATE
        -Wall -Wextra -Wpedantic
    )
    target_compile_options(test_tensor_ops PRIVATE
        -Wall -Wextra -Wpedantic
    )
    target_compile_options(benchmark_matmul PRIVATE
    -Wall -Wextra -Wpedantic
)
endif()

# Automated testing with CTest
enable_testing()

add_test(
    NAME TensorTests
    COMMAND test_tensor
)

add_test(
    NAME TensorOperationTests
    COMMAND test_tensor_ops
)

add_executable(
    test_linear tests/test_linear.cpp)
    target_include_directories(test_linear PRIVATE include
)

add_test(
    NAME LinearTests COMMAND test_linear
)


add_executable(test_activations tests/test_activations.cpp)
target_include_directories(test_activations PRIVATE include)
add_test(NAME ActivationTests COMMAND test_activations)

add_executable(test_linear_relu tests/test_linear_relu.cpp)
target_include_directories(test_linear_relu PRIVATE include)
add_test(NAME LinearReluTests COMMAND test_linear_relu)

add_executable(test_multi_layer tests/test_multi_layer.cpp)
target_include_directories(test_multi_layer PRIVATE include)
add_test(NAME MultiLayerTests COMMAND test_multi_layer)

add_executable(test_sequential tests/test_sequential.cpp)
target_include_directories(test_sequential PRIVATE include)
add_test(NAME SequentialTests COMMAND test_sequential)

add_executable(test_loss tests/test_loss.cpp)
target_include_directories(test_loss PRIVATE include)
add_test(NAME LossTests COMMAND test_loss)

add_executable(
    test_trainable_neuron
    tests/test_trainable_neuron.cpp
)

target_include_directories(test_trainable_neuron PRIVATE include)
add_test(NAME TrainableNeuronTests COMMAND test_trainable_neuron)
target_include_directories(
    test_trainable_neuron PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

if(MSVC)
    target_compile_options(test_trainable_neuron PRIVATE /W4)
else()
    target_compile_options(
        test_trainable_neuron PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()

#24-11-26: toegevoegd
add_executable(
    test_linear_backward
    tests/test_linear_backward.cpp
)

target_include_directories(
    test_linear_backward PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME LinearBackwardTests
    COMMAND test_linear_backward
)

if(MSVC)
    target_compile_options(test_linear_backward PRIVATE /W4)
else()
    target_compile_options(
        test_linear_backward PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()

add_executable(
    test_linear_relu_backward
    tests/test_linear_relu_backward.cpp
)

target_include_directories(
    test_linear_relu_backward PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME LinearReLUBackwardTests
    COMMAND test_linear_relu_backward
)

if(MSVC)
    target_compile_options(test_linear_relu_backward PRIVATE /W4)
else()
    target_compile_options(
        test_linear_relu_backward PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Gradient Descent optimizer tests
add_executable(
    test_gradient_descent
    tests/test_gradient_descent.cpp
)

target_include_directories(
    test_gradient_descent PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME GradientDescentTests
    COMMAND test_gradient_descent
)

if(MSVC)
    target_compile_options(test_gradient_descent PRIVATE /W4)
else()
    target_compile_options(
        test_gradient_descent PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Trainer tests
add_executable(
    test_trainer
    tests/test_trainer.cpp
)

target_include_directories(
    test_trainer PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME TrainerTests
    COMMAND test_trainer
)

if(MSVC)
    target_compile_options(test_trainer PRIVATE /W4)
else()
    target_compile_options(
        test_trainer PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Evaluator tests
add_executable(
    test_evaluator
    tests/test_evaluator.cpp
)

target_include_directories(
    test_evaluator PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME EvaluatorTests
    COMMAND test_evaluator
)

if(MSVC)
    target_compile_options(test_evaluator PRIVATE /W4)
else()
    target_compile_options(
        test_evaluator PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Neural network training demo

add_executable(
    training_demo
    src/training_demo.cpp
    src/demo/NetworkFactory.cpp
    src/demo/NetworkDiagnostics.cpp
    src/demo/OptimizerComparison.cpp
    src/demo/ModelCheckpointDemo.cpp
    src/demo/TrainingResumeDemo.cpp
    src/demo/TrainingExecutionDemo.cpp
    src/demo/LinearRegressionDemo.cpp
    src/demo/DemoSetup.cpp
    src/demo/DemoDataset.cpp
)

target_link_libraries(training_demo PRIVATE neural_engine)

target_include_directories(
    training_demo PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

if(MSVC)
    target_compile_options(training_demo PRIVATE /W4)
else()
    target_compile_options(
        training_demo PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Linear Leaky ReLU backward tests
add_executable(
    test_linear_leaky_relu
    tests/test_linear_leaky_relu.cpp
)

target_include_directories(
    test_linear_leaky_relu PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME LinearLeakyReLUBackwardTests
    COMMAND test_linear_leaky_relu
)

if(MSVC)
    target_compile_options(test_linear_leaky_relu PRIVATE /W4)
else()
    target_compile_options(
        test_linear_leaky_relu PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Sequential parameter restoration tests
add_executable(
    test_sequential_parameters
    tests/test_sequential_parameters.cpp
)

target_include_directories(
    test_sequential_parameters PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME SequentialParameterTests
    COMMAND test_sequential_parameters
)

if(MSVC)
    target_compile_options(test_sequential_parameters PRIVATE /W4)
else()
    target_compile_options(
        test_sequential_parameters PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Model Serializer tests
add_executable(
    test_model_serializer
    tests/test_model_serializer.cpp
)

target_link_libraries(test_model_serializer PRIVATE neural_engine)



# Training Checkpoint tests
add_executable(
    test_training_checkpoint
    tests/test_training_checkpoint.cpp
)

target_link_libraries(test_training_checkpoint PRIVATE neural_engine)

target_include_directories(
    test_training_checkpoint
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME TrainingCheckpointTests
    COMMAND test_training_checkpoint
)

if(MSVC)
    target_compile_options(test_training_checkpoint PRIVATE /W4)
else()
    target_compile_options(test_training_checkpoint PRIVATE -Wall -Wextra -Wpedantic)
endif()

target_include_directories(
    test_model_serializer PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME ModelSerializerTests
    COMMAND test_model_serializer
)

if(MSVC)
    target_compile_options(test_model_serializer PRIVATE /W4)
else()
    target_compile_options(
        test_model_serializer PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()

add_executable(
    test_momentum
    tests/test_momentum.cpp
)

target_include_directories(
    test_momentum
    PRIVATE include
)

add_test(
    NAME MomentumTests
    COMMAND test_momentum
)

add_executable(
    test_adam
    tests/test_adam.cpp
)

target_include_directories(
    test_adam
    PRIVATE include
)

add_test(
    NAME AdamTests
    COMMAND test_adam
)
# He Initializer tests
add_executable(
    test_initializers
    tests/test_initializers.cpp
)

target_include_directories(
    test_initializers
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME InitializerTests
    COMMAND test_initializers
)

if(MSVC)
    target_compile_options(test_initializers PRIVATE /W4)
else()
    target_compile_options(
        test_initializers PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Linear Sigmoid backward tests
add_executable(
    test_linear_sigmoid
    tests/test_linear_sigmoid.cpp
)

target_include_directories(
    test_linear_sigmoid PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME LinearSigmoidTests
    COMMAND test_linear_sigmoid
)

if(MSVC)
    target_compile_options(test_linear_sigmoid PRIVATE /W4)
else()
    target_compile_options(
        test_linear_sigmoid PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()

# Linear Tanh backward tests
add_executable(
    test_linear_tanh
    tests/test_linear_tanh.cpp
)

target_include_directories(
    test_linear_tanh PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME LinearTanhTests
    COMMAND test_linear_tanh
)

if(MSVC)
    target_compile_options(test_linear_tanh PRIVATE /W4)
else()
    target_compile_options(
        test_linear_tanh PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()



# Softmax tests
add_executable(
    test_softmax
    tests/test_softmax.cpp
)

target_include_directories(
    test_softmax PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME SoftmaxTests
    COMMAND test_softmax
)

if(MSVC)
    target_compile_options(test_softmax PRIVATE /W4)
else()
    target_compile_options(
        test_softmax PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Cross-Entropy tests
add_executable(
    test_cross_entropy
    tests/test_cross_entropy.cpp
)

target_include_directories(
    test_cross_entropy PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME CrossEntropyTests
    COMMAND test_cross_entropy
)

if(MSVC)
    target_compile_options(test_cross_entropy PRIVATE /W4)
else()
    target_compile_options(
        test_cross_entropy PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()

add_executable(test_softmax_cross_entropy
    tests/test_softmax_cross_entropy.cpp
)

target_include_directories(test_softmax_cross_entropy
    PRIVATE ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME SoftmaxCrossEntropyTests
    COMMAND test_softmax_cross_entropy
)

if(MSVC)
    target_compile_options(test_softmax_cross_entropy PRIVATE /W4)
else()
    target_compile_options(test_softmax_cross_entropy PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Classification tests
add_executable(
    test_classification
    tests/test_classification.cpp
)

target_include_directories(
    test_classification PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME ClassificationTests
    COMMAND test_classification
)

if(MSVC)
    target_compile_options(test_classification PRIVATE /W4)
else()
    target_compile_options(
        test_classification PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


add_executable(test_classification_hidden_layers
    tests/test_classification_hidden_layers.cpp
)

target_include_directories(test_classification_hidden_layers
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME ClassificationHiddenLayersTests
    COMMAND test_classification_hidden_layers
)

# Training History tests
add_executable(
    test_training_history
    tests/test_training_history.cpp
)

target_include_directories(
    test_training_history PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME TrainingHistoryTests
    COMMAND test_training_history
)

if(MSVC)
    target_compile_options(test_training_history PRIVATE /W4)
else()
    target_compile_options(
        test_training_history PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()


# Early Stopping tests
add_executable(
    test_early_stopping
    tests/test_early_stopping.cpp
)

target_include_directories(
    test_early_stopping PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

add_test(
    NAME EarlyStoppingTests
    COMMAND test_early_stopping
)

if(MSVC)
    target_compile_options(test_early_stopping PRIVATE /W4)
else()
    target_compile_options(
        test_early_stopping PRIVATE
        -Wall -Wextra -Wpedantic
    )
endif()
