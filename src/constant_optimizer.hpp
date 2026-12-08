#pragma once

#include <cstddef>

#include "./dataset.h"
#include "./polish.hpp"

struct gradient_descent_options {
    std::size_t iterations = 10;
    double learning_rate = 0.001;
};

// Fit one tree in place by full-batch gradient descent. Stop and restore the
// last accepted constants if a trial is invalid or makes training MSE worse.
void fit_constants(polish & candidate, dataset const & data, gradient_descent_options options = {});
