#pragma once

#include <span>

#include "./polish.hpp"

// Use the tape if primals are required for reverse mode differentiation. Tape idea taken from Operon.
double interpret_tape(polish const & tree, std::span<const double> variables, std::span<double> tape);
// Stack based solution is currently kept for performance testing.
double interpret_stack(polish const & tree, std::span<const double> variables, std::span<double> stack);
