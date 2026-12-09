cmake_minimum_required(VERSION 3.20)

project(NeuralEmbedding LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Centralized compiler warnings
function(enable_project_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic
        )
    endif()
endfunction()

# Centralized project include directories
function(enable_project_includes target)
    target_include_directories(${target} PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )
endfunction()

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

enable_project_includes(NeuralEmbedding)

# Matrix multiplication benchmark
add_executable(benchmark_matmul
    benchmarks/benchmark_matmul.cpp
)

enable_project_includes(benchmark_matmul)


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

enable_project_warnings(training_demo)



# Tensor unit tests
add_executable(test_tensor
    tests/test_tensor.cpp
)

enable_project_includes(test_tensor)

# Tensor operation tests
add_executable(test_tensor_ops
    tests/test_tensor_ops.cpp
)

enable_project_includes(test_tensor_ops)

# Compiler warnings
enable_project_warnings(NeuralEmbedding)
enable_project_warnings(test_tensor)
enable_project_warnings(test_tensor_ops)
enable_project_warnings(benchmark_matmul)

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
    test_linear
    tests/test_linear.cpp
)

enable_project_includes(test_linear)

add_test(
    NAME LinearTests COMMAND test_linear
)


add_executable(test_activations tests/test_activations.cpp)
enable_project_includes(test_activations)
add_test(NAME ActivationTests COMMAND test_activations)

add_executable(test_linear_relu tests/test_linear_relu.cpp)
enable_project_includes(test_linear_relu)
add_test(NAME LinearReluTests COMMAND test_linear_relu)

add_executable(test_multi_layer tests/test_multi_layer.cpp)
enable_project_includes(test_multi_layer)
add_test(NAME MultiLayerTests COMMAND test_multi_layer)

add_executable(test_sequential tests/test_sequential.cpp)
enable_project_includes(test_sequential)
add_test(NAME SequentialTests COMMAND test_sequential)

add_executable(test_loss tests/test_loss.cpp)
enable_project_includes(test_loss)
add_test(NAME LossTests COMMAND test_loss)

add_executable(
    test_trainable_neuron
    tests/test_trainable_neuron.cpp
)

enable_project_includes(test_trainable_neuron)

add_test(NAME TrainableNeuronTests COMMAND test_trainable_neuron)

enable_project_warnings(test_trainable_neuron)

# Linear backward tests
add_executable(
    test_linear_backward
    tests/test_linear_backward.cpp
)

enable_project_includes(test_linear_backward)

add_test(
    NAME LinearBackwardTests
    COMMAND test_linear_backward
)

enable_project_warnings(test_linear_backward)

# Linear ReLU backward tests
add_executable(
    test_linear_relu_backward
    tests/test_linear_relu_backward.cpp
)

enable_project_includes(test_linear_relu_backward)

add_test(
    NAME LinearReLUBackwardTests
    COMMAND test_linear_relu_backward
)

enable_project_warnings(test_linear_relu_backward)

# Gradient Descent optimizer tests
add_executable(
    test_gradient_descent
    tests/test_gradient_descent.cpp
)

enable_project_includes(test_gradient_descent)

add_test(
    NAME GradientDescentTests
    COMMAND test_gradient_descent
)

enable_project_warnings(test_gradient_descent)

# Trainer tests
add_executable(
    test_trainer
    tests/test_trainer.cpp
)

enable_project_includes(test_trainer)

add_test(
    NAME TrainerTests
    COMMAND test_trainer
)

enable_project_warnings(test_trainer)

# Evaluator tests
add_executable(
    test_evaluator
    tests/test_evaluator.cpp
)

enable_project_includes(test_evaluator)

add_test(
    NAME EvaluatorTests
    COMMAND test_evaluator
)

enable_project_warnings(test_evaluator)


# Linear Leaky ReLU backward tests
add_executable(
    test_linear_leaky_relu
    tests/test_linear_leaky_relu.cpp
)

enable_project_includes(test_linear_leaky_relu)

add_test(
    NAME LinearLeakyReLUBackwardTests
    COMMAND test_linear_leaky_relu
)

enable_project_warnings(test_linear_leaky_relu)


# Sequential parameter restoration tests
add_executable(
    test_sequential_parameters
    tests/test_sequential_parameters.cpp
)

enable_project_includes(test_sequential_parameters)

add_test(
    NAME SequentialParameterTests
    COMMAND test_sequential_parameters
)

enable_project_warnings(test_sequential_parameters)


# Model Serializer tests
add_executable(
    test_model_serializer
    tests/test_model_serializer.cpp
)

target_link_libraries(test_model_serializer PRIVATE neural_engine)

add_test(
    NAME ModelSerializerTests
    COMMAND test_model_serializer
)

enable_project_warnings(test_model_serializer)


# Training Checkpoint tests
add_executable(
    test_training_checkpoint
    tests/test_training_checkpoint.cpp
)

target_link_libraries(test_training_checkpoint PRIVATE neural_engine)

add_test(
    NAME TrainingCheckpointTests
    COMMAND test_training_checkpoint
)

enable_project_warnings(test_training_checkpoint)


# Momentum optimizer tests
add_executable(
    test_momentum
    tests/test_momentum.cpp
)

enable_project_includes(test_momentum)

add_test(
    NAME MomentumTests
    COMMAND test_momentum
)


# Adam optimizer tests
add_executable(
    test_adam
    tests/test_adam.cpp
)

enable_project_includes(test_adam)

add_test(
    NAME AdamTests
    COMMAND test_adam
)


# He Initializer tests
add_executable(
    test_initializers
    tests/test_initializers.cpp
)

enable_project_includes(test_initializers)

add_test(
    NAME InitializerTests
    COMMAND test_initializers
)

enable_project_warnings(test_initializers)


# Linear Sigmoid backward tests
add_executable(
    test_linear_sigmoid
    tests/test_linear_sigmoid.cpp
)

enable_project_includes(test_linear_sigmoid)

add_test(
    NAME LinearSigmoidTests
    COMMAND test_linear_sigmoid
)

enable_project_warnings(test_linear_sigmoid)


# Linear Tanh backward tests
add_executable(
    test_linear_tanh
    tests/test_linear_tanh.cpp
)

enable_project_includes(test_linear_tanh)

add_test(
    NAME LinearTanhTests
    COMMAND test_linear_tanh
)

enable_project_warnings(test_linear_tanh)


# Softmax tests
add_executable(
    test_softmax
    tests/test_softmax.cpp
)

enable_project_includes(test_softmax)

add_test(
    NAME SoftmaxTests
    COMMAND test_softmax
)

enable_project_warnings(test_softmax)


# Cross-Entropy tests
add_executable(
    test_cross_entropy
    tests/test_cross_entropy.cpp
)

enable_project_includes(test_cross_entropy)

add_test(
    NAME CrossEntropyTests
    COMMAND test_cross_entropy
)

enable_project_warnings(test_cross_entropy)


# Softmax Cross-Entropy tests
add_executable(
    test_softmax_cross_entropy
    tests/test_softmax_cross_entropy.cpp
)

enable_project_includes(test_softmax_cross_entropy)

add_test(
    NAME SoftmaxCrossEntropyTests
    COMMAND test_softmax_cross_entropy
)

enable_project_warnings(test_softmax_cross_entropy)


# Classification tests
add_executable(
    test_classification
    tests/test_classification.cpp
)

enable_project_includes(test_classification)

add_test(
    NAME ClassificationTests
    COMMAND test_classification
)

enable_project_warnings(test_classification)


# Classification hidden layers tests
add_executable(
    test_classification_hidden_layers
    tests/test_classification_hidden_layers.cpp
)

enable_project_includes(test_classification_hidden_layers)

add_test(
    NAME ClassificationHiddenLayersTests
    COMMAND test_classification_hidden_layers
)


# Training History tests
add_executable(
    test_training_history
    tests/test_training_history.cpp
)

enable_project_includes(test_training_history)

add_test(
    NAME TrainingHistoryTests
    COMMAND test_training_history
)

enable_project_warnings(test_training_history)

# Early Stopping tests
add_executable(
    test_early_stopping
    tests/test_early_stopping.cpp
)

enable_project_includes(test_early_stopping)

add_test(
    NAME EarlyStoppingTests
    COMMAND test_early_stopping
)

enable_project_warnings(test_early_stopping)
