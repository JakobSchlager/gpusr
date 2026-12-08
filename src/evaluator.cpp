#include "./evaluator.h"
#include "./interpreter.hpp"

#include <cmath>
#include <limits>

double evaluate_tree(polish const & candidate, dataset const & data, std::span<double> tape) {
    double constexpr infinity = std::numeric_limits<double>::infinity();
    if (data.rows == 0) return infinity;

    auto const y_index = data.cols - 1;
    double sse = 0.0;
    for (auto const row : data.rows_view()) {
        double const prediction = interpret_tape(candidate, row.first(y_index), tape);
        double const residual = prediction - row[y_index];
        sse += residual * residual;
        if (!std::isfinite(sse)) return infinity;
    }
    return sse / data.rows;
}

cpu_evaluator::cpu_evaluator(dataset const & data) : m_data{data} {}

std::vector<double> cpu_evaluator::evaluate(std::vector<polish> const & population) const {
    std::vector<double> results;
    results.reserve(population.size());

    std::vector<double> tape;
    for (auto const & candidate : population) {
        tape.resize(std::get<0>(candidate).size());
        results.push_back(evaluate_tree(candidate, m_data, tape));
    }
    return results;
}
