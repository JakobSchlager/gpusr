#pragma once

template <typename F>
double center_difference(F const & f, double x, double step = 1e-5) {
    double const above = f(x + step);
    double const below = f(x - step);
    return (above - below) / (2 * step);
}
