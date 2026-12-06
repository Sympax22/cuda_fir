#include "random.hpp"

#include <random>
#include <vector>

// Returns n floats drawn uniformly from [-1, 1).
// A fixed seed makes every test run use the same values, so failures are reproducible.
std::vector<float> random_vector(std::size_t n, unsigned int seed)
{
    std::mt19937 gen{seed};
    std::uniform_real_distribution<float> dist{-1.0f, 1.0f};

    std::vector<float> v(n);
    for (float& value : v)
    {
        value = dist(gen);
    }
    return v;
}