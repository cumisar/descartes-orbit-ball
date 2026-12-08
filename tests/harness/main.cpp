#include "harness.hpp"

#include <cstddef>
#include <span>

int main(int argc, char** argv)
{
    return descartes_test::run(std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)});
}
