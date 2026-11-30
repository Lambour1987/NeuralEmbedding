#pragma once

#include "Sequential.h"

#include <iosfwd>
#include <string>

class ModelSerializer {
public:
    void save(
        const Sequential& network,
        const std::string& filename
    ) const;

    void load(
        Sequential& network,
        const std::string& filename
    ) const;

    void save(
        const Sequential& network,
        std::ostream& stream
    ) const;

    void load(
        Sequential& network,
        std::istream& stream
    ) const;
};