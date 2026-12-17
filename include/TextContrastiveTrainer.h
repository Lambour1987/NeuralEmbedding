//17-12-26


#pragma once

#include "TextTokenizer.h"
#include "Vocabulary.h"
#include "Embedding.h"
#include "MeanPooling.h"
#include "TrainableOptimizer.h"

#include <string>
#include <vector>

struct ContrastiveExample
{
    std::string first_text;
    std::string second_text;
    bool similar;
};

class TextContrastiveTrainer
{
public:
    TextContrastiveTrainer(
        TextTokenizer& tokenizer,
        Vocabulary& vocabulary,
        Embedding& embedding,
        MeanPooling& pooling,
        TrainableOptimizer& optimizer
    );

    float train_step(
        const std::string& first_text,
        const std::string& second_text,
        bool similar,
        float margin = 1.0f
    );

    float train_batch(
        const std::vector<ContrastiveExample>& examples,
        float margin = 1.0f
    );

private:
    TextTokenizer& tokenizer_;
    Vocabulary& vocabulary_;
    Embedding& embedding_;
    MeanPooling& pooling_;
    TrainableOptimizer& optimizer_;

    float process_example(
        const ContrastiveExample& example,
        float margin,
        float gradient_scale
    );
};
