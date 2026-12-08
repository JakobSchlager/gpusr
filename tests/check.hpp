#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>

inline void check(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

inline void check_near(double actual, double expected, double tolerance, std::string_view message) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << message << ": expected " << expected << ", got " << actual << '\n';
        std::exit(EXIT_FAILURE);
    }
}
