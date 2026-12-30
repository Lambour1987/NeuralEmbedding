cmake_minimum_required(VERSION 3.20)

project(NeuralEmbedding LANGUAGES C CXX)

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


# Helper for registering engine tests
function(add_engine_test target test_name source_file)
    cmake_parse_arguments(
        ARG
        "LINK_ENGINE;ENABLE_WARNINGS"
        ""
        ""
        ${ARGN}
    )

    add_executable(${target}
        ${source_file}
    )

    enable_project_includes(${target})

    if(ARG_LINK_ENGINE)
        target_link_libraries(${target} PRIVATE neural_engine)
    endif()

    if(ARG_ENABLE_WARNINGS)
        enable_project_warnings(${target})
    endif()

    add_test(
        NAME ${test_name}
        COMMAND ${target}
    )
endfunction()


# Unicode support
include(FetchContent)

set(UTF8PROC_INSTALL OFF CACHE BOOL "" FORCE)
set(UTF8PROC_ENABLE_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    utf8proc
    GIT_REPOSITORY https://github.com/JuliaStrings/utf8proc.git
    GIT_TAG v2.12.0
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(utf8proc)

# Neural Network Engine library
add_library(neural_engine STATIC
    src/ModelSerializer.cpp
    src/TrainingCheckpoint.cpp
    src/TextTokenizer.cpp
    src/Vocabulary.cpp
    src/Embedding.cpp
    src/PositionalEncoding.cpp
    src/SelfAttention.cpp
    src/TrainableGradientDescent.cpp
    src/TrainableAdam.cpp
    src/MeanPooling.cpp
    src/GRUEncoder.cpp
    src/TextContrastiveTrainer.cpp
    src/ContrastiveDataset.cpp
    src/ContrastiveDatasetLoader.cpp
    src/ContrastiveTrainingLoop.cpp
    src/EmbeddingModelSerializer.cpp
    src/TextEmbeddingModel.cpp
)

target_include_directories(neural_engine
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_features(neural_engine
    PUBLIC
    cxx_std_20
)

target_link_libraries(neural_engine
    PRIVATE
    utf8proc::utf8proc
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

# Text embedding training example
add_executable(
    text_embedding_training
    examples/text_embedding_training.cpp
)

target_link_libraries(
    text_embedding_training
    PRIVATE neural_engine
)

enable_project_warnings(text_embedding_training)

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


add_engine_test(
    test_linear
    LinearTests
    tests/test_linear.cpp
)

add_engine_test(
    test_activations
    ActivationTests
    tests/test_activations.cpp
)

add_engine_test(
    test_linear_relu
    LinearReluTests
    tests/test_linear_relu.cpp
)

add_engine_test(
    test_multi_layer
    MultiLayerTests
    tests/test_multi_layer.cpp
)

add_engine_test(
    test_sequential
    SequentialTests
    tests/test_sequential.cpp
)

add_engine_test(
    test_loss
    LossTests
    tests/test_loss.cpp
)

add_engine_test(
    test_trainable_neuron
    TrainableNeuronTests
    tests/test_trainable_neuron.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_linear_backward
    LinearBackwardTests
    tests/test_linear_backward.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_linear_relu_backward
    LinearReLUBackwardTests
    tests/test_linear_relu_backward.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_gradient_descent
    GradientDescentTests
    tests/test_gradient_descent.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_trainer
    TrainerTests
    tests/test_trainer.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_evaluator
    EvaluatorTests
    tests/test_evaluator.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_linear_leaky_relu
    LinearLeakyReLUBackwardTests
    tests/test_linear_leaky_relu.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_sequential_parameters
    SequentialParameterTests
    tests/test_sequential_parameters.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_model_serializer
    ModelSerializerTests
    tests/test_model_serializer.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_training_checkpoint
    TrainingCheckpointTests
    tests/test_training_checkpoint.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)


# Momentum optimizer tests
add_engine_test(
    test_momentum
    MomentumTests
    tests/test_momentum.cpp
)

# Adam optimizer tests
add_engine_test(
    test_adam
    AdamTests
    tests/test_adam.cpp
)

# He Initializer tests
add_engine_test(
    test_initializers
    InitializerTests
    tests/test_initializers.cpp
    ENABLE_WARNINGS
)

# Linear Sigmoid backward tests
add_engine_test(
    test_linear_sigmoid
    LinearSigmoidTests
    tests/test_linear_sigmoid.cpp
    ENABLE_WARNINGS
)

# Linear Tanh backward tests
add_engine_test(
    test_linear_tanh
    LinearTanhTests
    tests/test_linear_tanh.cpp
    ENABLE_WARNINGS
)

# Softmax tests
add_engine_test(
    test_softmax
    SoftmaxTests
    tests/test_softmax.cpp
    ENABLE_WARNINGS
)

# Cross-Entropy tests
add_engine_test(
    test_cross_entropy
    CrossEntropyTests
    tests/test_cross_entropy.cpp
    ENABLE_WARNINGS
)

# Softmax Cross-Entropy tests
add_engine_test(
    test_softmax_cross_entropy
    SoftmaxCrossEntropyTests
    tests/test_softmax_cross_entropy.cpp
    ENABLE_WARNINGS
)

# Classification tests
add_engine_test(
    test_classification
    ClassificationTests
    tests/test_classification.cpp
    ENABLE_WARNINGS
)

# Classification hidden layers tests
add_engine_test(
    test_classification_hidden_layers
    ClassificationHiddenLayersTests
    tests/test_classification_hidden_layers.cpp
)

# Training History tests
add_engine_test(
    test_training_history
    TrainingHistoryTests
    tests/test_training_history.cpp
    ENABLE_WARNINGS
)

# Early Stopping tests
add_engine_test(
    test_early_stopping
    EarlyStoppingTests
    tests/test_early_stopping.cpp
    ENABLE_WARNINGS
)

# Text Tokenizer tests
add_engine_test(
    test_text_tokenizer
    TextTokenizerTests
    tests/test_text_tokenizer.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

# Vocabulary tests
add_engine_test(
    test_vocabulary
    VocabularyTests
    tests/test_vocabulary.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_embedding
    EmbeddingTests
    tests/test_embedding.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_positional_encoding
    PositionalEncodingTests
    tests/test_positional_encoding.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_self_attention
    SelfAttentionTests
    tests/test_self_attention.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_parameter
    ParameterTests
    tests/test_parameter.cpp
    ENABLE_WARNINGS
)

add_engine_test(
    test_trainable
    TrainableTests
    tests/test_trainable.cpp
    ENABLE_WARNINGS
)

add_engine_test(
        test_parameter_update 
        ParameterUpdateTests 
        tests/test_parameter_update.cpp 
        ENABLE_WARNINGS
)

add_engine_test(
        test_trainable_gradient_descent
        TrainableGradientDescentTests
        tests/test_trainable_gradient_descent.cpp
        LINK_ENGINE
        ENABLE_WARNINGS
)

add_engine_test(
    test_trainable_adam
    TrainableAdamTests
    tests/test_trainable_adam.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_mean_pooling
    MeanPoolingTests
    tests/test_mean_pooling.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_gru_encoder
    GRUEncoderTests
    tests/test_gru_encoder.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_text_embedding_pipeline
    TextEmbeddingPipelineTests
    tests/test_text_embedding_pipeline.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_text_contrastive_trainer
    TextContrastiveTrainerTests
    tests/test_text_contrastive_trainer.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_contrastive_dataset
    ContrastiveDatasetTests
    tests/test_contrastive_dataset.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_contrastive_dataset_loader
    ContrastiveDatasetLoaderTests
    tests/test_contrastive_dataset_loader.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_contrastive_training_integration
    ContrastiveTrainingIntegrationTests
    tests/test_contrastive_training_integration.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_contrastive_training_loop
    ContrastiveTrainingLoopTests
    tests/test_contrastive_training_loop.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_embedding_model_serializer
    EmbeddingModelSerializerTests
    tests/test_embedding_model_serializer.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)

add_engine_test(
    test_text_embedding_model
    TextEmbeddingModelTests
    tests/test_text_embedding_model.cpp
    LINK_ENGINE
    ENABLE_WARNINGS
)