#pragma once

#include <tuple>
#include <vector>

// Prefix tree: node types, node payloads, and subtree sizes (including the root).
using polish = std::tuple<std::vector<int>, std::vector<double>, std::vector<int>>;
