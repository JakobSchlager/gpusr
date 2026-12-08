#include "check.hpp"
#include "constant_optimizer.hpp"
#include "evaluator.h"
#include "operators.hpp"
#include "ad.hpp"
#include "interpreter.hpp"

#include <print>
#include <limits>
#include <stdexcept>

namespace {

constexpr int unary = static_cast<int>(type::OP_1);
constexpr int binary = static_cast<int>(type::OP_2);
constexpr int constant = static_cast<int>(type::CONSTANT);
constexpr int variable = static_cast<int>(type::VARIABLE_INDEX);

constexpr double op(op_code code) { return static_cast<int>(code); }

// TODO: may be able to split this up better
// checks the derivatives, mean calculation and fitting for ax + b with a = b = 0
void check_simple_example() {
    dataset const data { 
	    .data = { 
		-1, -1,
                 1,  5
	    }, 
            .rows = 2, .cols = 2 
    };
    
    // a * x + b = y
    // initialize a = b = 0
    polish expr {
	    { binary, binary, constant, variable, constant },
	    { op(op_code::ADD), op(op_code::MUL), 0, 0, 0 },
	    { 5, 3, 1, 1, 1 }
    };
    
    // gradient should be [-1, 1] for D_1, [1, 1] for D_2
    std::array<double, 5> tape;
    std::array<double, 5> adjoints;

    auto row = data.rows_view().front();
    interpret_tape(expr, row.first(row.size() - 1), tape);
    backwards(expr, tape, adjoints);
    check(adjoints[2] == -1, "df/da should be -1");
    check(adjoints[4] ==  1, "df/db should be 1");
    
    row = data.rows_view()[1];
    interpret_tape(expr, row.first(row.size() - 1), tape);
    backwards(expr, tape, adjoints);
    check(adjoints[2] == 1, "df/da should be 1");
    check(adjoints[4] == 1, "df/db should be 1");

    // for the gradient step: (1/N) * sum_i [2 * (f(x_i) - y_i) * df/dc(x_i)]
    // D_1: 2*(0 - (-1)) = 2
    // D_2: 2*(0 - 5)    = -10
    // Gives [-6, -4]
    //
    // One iteration with lr = 0.25 should then give:
    // [0 + 1.5, 0 + 1] = [1.5, 1]

    fit_constants(expr, data, { .iterations = 1, .learning_rate = 0.25});
    auto const & [_, instances, _] = expr;
    check(instances[2] == 1.5, "a should be 1.5 after one iteration");
    check(instances[4] == 1  , "b should be 1   after one iteration");
    
    // optimim should be  [3, 2] via least squares
    // -a + b = -1
    //  a + b =  5
    //     2b =  4 => b = 2, a = 3
    fit_constants(expr, data, { .iterations = 20, .learning_rate = 0.25});
    check_near(instances[2], 3, 1e-5, "a should be close to 3");
    check_near(instances[4], 2, 1e-5, "b should be close to 2");
}

} // namespace

int main() {
    check_simple_example();
}
