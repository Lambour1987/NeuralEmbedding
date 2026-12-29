//17-12-26



#include "ContrastiveDatasetLoader.h"

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    std::vector<std::string> parse_csv_line(
        const std::string& line
    )
    {
        std::vector<std::string> fields;
        std::string field;

        bool inside_quotes = false;
        bool quote_closed = false;

        for (std::size_t i = 0; i < line.size(); ++i)
        {
            const char character = line[i];

            if (inside_quotes)
            {
                if (character == '"')
                {
                    if (i + 1 < line.size() &&
                        line[i + 1] == '"')
                    {
                        field += '"';
                        ++i;
                    }
                    else
                    {
                        inside_quotes = false;
                        quote_closed = true;
                    }
                }
                else
                {
                    field += character;
                }
            }
            else if (character == ',')
            {
                fields.push_back(field);
                field.clear();
                quote_closed = false;
            }
            else if (character == '"' && field.empty() &&
                     !quote_closed)
            {
                inside_quotes = true;
            }
            else if (quote_closed)
            {
                throw std::runtime_error(
                    "Unexpected character after closing CSV quote"
                );
            }
            else if (character == '"')
            {
                throw std::runtime_error(
                    "Unexpected quote in unquoted CSV field"
                );
            }
            else
            {
                field += character;
            }
        }

        if (inside_quotes)
        {
            throw std::runtime_error(
                "Unterminated quoted CSV field"
            );
        }

        fields.push_back(field);

        return fields;
    }
}

ContrastiveDataset ContrastiveDatasetLoader::load(
    const std::string& filename
) const
{
    std::ifstream file(filename);

    if (!file)
    {
        throw std::runtime_error(
            "Could not open contrastive dataset file"
        );
    }

    return load(file);
}

ContrastiveDataset ContrastiveDatasetLoader::load(
    std::istream& stream
) const
{
    ContrastiveDataset dataset;

    std::string header;

    if (!std::getline(stream, header))
    {
        throw std::runtime_error(
            "Contrastive dataset is empty"
        );
    }

    // Ondersteun Windows-regelafbrekingen (CRLF).
    if (!header.empty() && header.back() == '\r')
    {
        header.pop_back();
    }

    if (header.size() >= 3 &&
        static_cast<unsigned char>(header[0]) == 0xEF &&
        static_cast<unsigned char>(header[1]) == 0xBB &&
        static_cast<unsigned char>(header[2]) == 0xBF)
    {
        header.erase(0, 3);
    }

    const std::vector<std::string> header_fields =
    parse_csv_line(header);

    if (header_fields.size() != 3 ||
        header_fields[0] != "first_text" ||
        header_fields[1] != "second_text" ||
        header_fields[2] != "similar")
    {
        throw std::runtime_error(
            "Invalid contrastive dataset CSV header"
        );
    }

        std::string line;
    std::size_t line_number = 1;

    while (std::getline(stream, line))
    {
        ++line_number;

        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }

        const std::vector<std::string> fields =
            parse_csv_line(line);

        if (fields.size() != 3)
        {
            throw std::runtime_error(
                "Invalid number of CSV fields at line " +
                std::to_string(line_number)
            );
        }

        if (fields[0].empty() || fields[1].empty())
        {
            throw std::runtime_error(
                "Empty text field at line " +
                std::to_string(line_number)
            );
        }

        bool similar;

        if (fields[2] == "true")
        {
            similar = true;
        }
        else if (fields[2] == "false")
        {
            similar = false;
        }
        else
        {
            throw std::runtime_error(
                "Invalid similarity value at line " +
                std::to_string(line_number)
            );
        }

        dataset.add({
            fields[0],
            fields[1],
            similar
        });
    }

    return dataset;
}
