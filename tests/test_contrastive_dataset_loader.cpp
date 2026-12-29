//17-12-26
//17-12-26: volledig vervangen

//17-12-26

#include "ContrastiveDatasetLoader.h"

#include <cassert>
#include <sstream>
#include <stdexcept>
#include <string>

namespace
{
    void expect_exception(
        const std::string& csv
    )
    {
        std::istringstream input(csv);
        ContrastiveDatasetLoader loader;

        bool exception_thrown = false;

        try
        {
            loader.load(input);
        }
        catch (const std::runtime_error&)
        {
            exception_thrown = true;
        }

        assert(exception_thrown);
    }
}

int main()
{
    ContrastiveDatasetLoader loader;

    // Test 1: Valid CSV
    {
        std::istringstream input(
            "first_text,second_text,similar\n"
            "\"De kat slaapt\",\"Een poes rust\",true\n"
            "\"De hond rent\",\"De auto rijdt\",false\n"
        );

        const ContrastiveDataset dataset = loader.load(input);

        assert(dataset.size() == 2);

        const auto examples = dataset.get_batch(0, 2);

        assert(examples[0].first_text == "De kat slaapt");
        assert(examples[0].second_text == "Een poes rust");
        assert(examples[0].similar);

        assert(examples[1].first_text == "De hond rent");
        assert(examples[1].second_text == "De auto rijdt");
        assert(!examples[1].similar);
    }

    // Test 2: Header-only CSV
    {
        std::istringstream input(
            "first_text,second_text,similar\n"
        );

        const ContrastiveDataset dataset = loader.load(input);

        assert(dataset.empty());
        assert(dataset.size() == 0);
    }
        // Test 3: Quoted CSV header
    {
        std::istringstream input(
            "\"first_text\",\"second_text\",\"similar\"\n"
            "\"The horse eats grass\",\"The horse eats plants\",true\n"
        );

        const ContrastiveDataset dataset = loader.load(input);

        assert(dataset.size() == 1);

        const auto examples = dataset.get_batch(0, 1);

        assert(examples[0].first_text == "The horse eats grass");
        assert(examples[0].second_text == "The horse eats plants");
        assert(examples[0].similar);
    }
        // Test: UTF-8 BOM in CSV header
    {
        std::istringstream input(
            "\xEF\xBB\xBF\"first_text\",\"second_text\",\"similar\"\n"
            "\"The horse eats grass\",\"The horse eats plants\",true\n"
        );

        const ContrastiveDataset dataset = loader.load(input);

        assert(dataset.size() == 1);

        const auto examples = dataset.get_batch(0, 1);

        assert(examples[0].first_text == "The horse eats grass");
        assert(examples[0].second_text == "The horse eats plants");
        assert(examples[0].similar);
    }

    // Test 3: Commas and escaped quotes
    {
        std::istringstream input(
            "first_text,second_text,similar\n"
            "\"De kat, die slaapt\",\"Hij zei \"\"hallo\"\"\",true\n"
        );

        const ContrastiveDataset dataset = loader.load(input);

        assert(dataset.size() == 1);

        const auto examples = dataset.get_batch(0, 1);

        assert(examples[0].first_text == "De kat, die slaapt");
        assert(examples[0].second_text == "Hij zei \"hallo\"");
        assert(examples[0].similar);
    }

    // Test 4: Invalid CSV
    expect_exception(
        "text1,text2,similar\n"
    );

    expect_exception(
        "first_text,second_text,similar\n"
        "\"De kat slaapt\",true\n"
    );

    expect_exception(
        "first_text,second_text,similar\n"
        "\"De kat slaapt\",\"Een poes rust\",yes\n"
    );

    expect_exception(
        "first_text,second_text,similar\n"
        "\"\",\"Een poes rust\",true\n"
    );

    expect_exception(
        "first_text,second_text,similar\n"
        "\"De kat slaapt,\"Een poes rust\",true\n"
    );

    return 0;
}
