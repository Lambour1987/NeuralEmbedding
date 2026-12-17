//17-12-26

#include "ContrastiveDataset.h"

#include <cassert>

int main()
{
    ContrastiveDataset dataset;

    assert(dataset.empty());
    assert(dataset.size() == 0);

    ContrastiveExample example{
        "De kat zit op de mat.",
        "Een kat ligt op een kleed.",
        true
    };

    dataset.add(example);

    assert(!dataset.empty());
    assert(dataset.size() == 1);

    const auto batch = dataset.get_batch(0, 1);

    assert(batch.size() == 1);
    assert(batch[0].first_text == "De kat zit op de mat.");
    assert(batch[0].second_text == "Een kat ligt op een kleed.");
    assert(batch[0].similar);

    const auto empty_batch = dataset.get_batch(1, 1);
    assert(empty_batch.empty());

    const auto zero_batch = dataset.get_batch(0, 0);
    assert(zero_batch.empty());

    ContrastiveExample second_example{
        "De hond rent.",
        "Een auto rijdt.",
        false
    };

    dataset.add(second_example);

    assert(dataset.size() == 2);

    const auto full_batch = dataset.get_batch(0, 2);

    assert(full_batch.size() == 2);
    assert(full_batch[0].similar);
    assert(!full_batch[1].similar);
    assert(full_batch[1].first_text == "De hond rent.");

    return 0;
}