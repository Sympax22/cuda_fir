#pragma once

#include <vector>

// Returns n floats drawn uniformly from [-1, 1).
// A fixed seed makes every test run use the same values, so failures are reproducible.
std::vector<float> random_vector(std::size_t n, unsigned int seed = 42);