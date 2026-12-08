#include "evaluator.h"
#include "interpreter.hpp"
#include "operators.hpp"
#include "dataset_column_major.h"

#include <array>
#include <cassert>
#include <cmath>
#include <limits>

namespace {

// parents and children occupy different slots.
// GCC otherwise won't vectorize this.
template<std::size_t WIDTH>
void apply_binary(double * __restrict out, double const * lhs, double const * rhs, auto op) {
    for (std::size_t lane = 0; lane < WIDTH; ++lane) {
        out[lane] = op(lhs[lane], rhs[lane]);
    }
}

template<std::size_t WIDTH>
bool interpret_batch(
    polish const & tree,
    auto batch,
    std::vector<std::array<double, WIDTH>> & tape
) {
    auto const & [types, instances, sizes] = tree;
    assert(!types.empty() && tape.size() >= types.size());
    assert(batch.extent(0) == WIDTH);

    for (std::size_t end = types.size(); end > 0; --end) {
        auto const index = end - 1;
        switch (static_cast<type>(types[index])) {
            case type::VARIABLE_INDEX: {
                auto const feature = static_cast<std::size_t>(instances[index]);
                for (std::size_t lane = 0; lane < WIDTH; ++lane) {
                    tape[index][lane] = batch[lane, feature];
                }
                break;
            }
            case type::CONSTANT:
                tape[index].fill(instances[index]);
                break;
            case type::OP_1: {
                auto const apply = [&](auto op) {
                    for (std::size_t lane = 0; lane < WIDTH; ++lane) {
                        tape[index][lane] = op(tape[index + 1][lane]);
                    }
                };
                switch (static_cast<op_code>(instances[index])) {
                    case op_code::SIN:  apply([](double v) { return std::sin(v); }); break;
                    case op_code::COS:  apply([](double v) { return std::cos(v); }); break;
                    case op_code::SQRT: apply([](double v) { return std::sqrt(v); }); break;
                    case op_code::EXP:  apply([](double v) { return std::exp(v); }); break;
                    case op_code::LOG:  apply([](double v) { return std::log(v); }); break;
                    default: return false;
                }
                break;
            }
            case type::OP_2: {
                auto const left  = index + 1;
                auto const right = left + sizes[left];
                auto const apply = [&](auto op) {
                    apply_binary<WIDTH>(tape[index].data(), tape[left].data(), tape[right].data(), op);
                };
                switch (static_cast<op_code>(instances[index])) {
                    case op_code::ADD: apply([](double a, double b) { return a + b; }); break;
                    case op_code::SUB: apply([](double a, double b) { return a - b; }); break;
                    case op_code::MUL: apply([](double a, double b) { return a * b; }); break;
                    case op_code::DIV: apply([](double a, double b) { return a / b; }); break;
                    default: return false;
                }
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

} // namespace

double evaluate_tree_batched(polish const & candidate, dataset_column_major const & data) {
    std::size_t constexpr width = 8;
    double constexpr infinity = std::numeric_limits<double>::infinity();
    if (data.rows == 0) return infinity;

    auto const node_count = std::get<0>(candidate).size();
    auto const y_index = data.cols - 1;
    double sse = 0.0;
    auto const score_batch = [&]<std::size_t WIDTH>(
        std::size_t start, std::vector<std::array<double, WIDTH>> & tape
    ) {
        auto const batch = data.view(start, WIDTH);
        if (!interpret_batch(candidate, batch, tape)) return false;

        for (std::size_t lane = 0; lane < WIDTH; ++lane) {
            double const residual = tape[0][lane] - batch[lane, y_index];
            sse += residual * residual;
        }
        return std::isfinite(sse);
    };

    auto const full_rows = data.rows - data.rows % width;
    std::vector<std::array<double, width>> tape(node_count);
    for (std::size_t row = 0; row < full_rows; row += width) {
        if (!score_batch(row, tape)) return infinity;
    }

    if (full_rows < data.rows) {
        std::vector<std::array<double, 1>> tail_tape(node_count);
        for (std::size_t row = full_rows; row < data.rows; ++row) {
            if (!score_batch(row, tail_tape)) return infinity;
        }
    }
    return sse / data.rows;
}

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
