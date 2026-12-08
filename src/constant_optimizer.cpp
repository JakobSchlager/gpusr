#include "./constant_optimizer.hpp"
#include "./ad.hpp"
#include "./evaluator.h"
#include "./interpreter.hpp"
#include "./operators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace {

bool is_constant(int node_type) {
    return node_type == static_cast<int>(type::CONSTANT);
}

std::optional<double> try_accumulate_gradient(
    polish const & candidate, dataset const & data, std::span<double> tape,
    std::span<double> adjoints, std::span<double> gradient_sum
) {
    auto const & types = std::get<0>(candidate);
    auto const y_index = data.cols - 1;
    std::ranges::fill(gradient_sum, 0.0);
    double sse = 0.0;

    for (auto const row : data.rows_view()) {
        double const prediction = interpret_tape(candidate, row.first(y_index), tape);
        double const residual = prediction - row[y_index];
        sse += residual * residual;
        if (!std::isfinite(sse)) return std::nullopt;

        backwards(candidate, tape, adjoints);
        for (std::size_t i = 0; i < types.size(); ++i) {
            if (!is_constant(types[i])) continue;
            gradient_sum[i] += (2 * residual) * adjoints[i];
            if (!std::isfinite(gradient_sum[i])) return std::nullopt;
        }
    }
    return sse / data.rows;
}

} // namespace

void fit_constants(polish & candidate, dataset const & data, gradient_descent_options options) {
    auto & [types, instances, sizes] = candidate;
    if (options.iterations == 0 || data.rows == 0 || std::ranges::none_of(types, is_constant)) return;

    std::vector<double> tape(types.size());
    std::vector<double> adjoints(types.size());
    std::vector<double> gradient_sum(types.size());

    auto previous_instances = instances;
    double best_mse = std::numeric_limits<double>::infinity();

    for (std::size_t it = 0; it < options.iterations; ++it) {
        auto const mse = try_accumulate_gradient(candidate, data, tape, adjoints, gradient_sum);
        if (!mse || *mse > best_mse) {
            instances = previous_instances;
            return;
        }
        best_mse = *mse;
        previous_instances = instances;

        for (std::size_t i = 0; i < types.size(); ++i) {
            if (!is_constant(types[i])) continue;
            instances[i] -= options.learning_rate * (gradient_sum[i] / data.rows);
            if (!std::isfinite(instances[i])) {
                instances = previous_instances;
                return;
            }
        }
    }

    // Nothing would otherwise score the final trial before we accept it.
    double const final_mse = evaluate_tree(candidate, data, tape);
    if (!std::isfinite(final_mse) || final_mse > best_mse) instances = previous_instances;
}
