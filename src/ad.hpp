#pragma once

#include <span>

#include "./polish.hpp"

// https://arxiv.org/abs/1502.05767
// primals must come from interpret_tape() for the same tree and row.
void backwards(polish const & tree, std::span<const double> primals, std::span<double> adjoints);
