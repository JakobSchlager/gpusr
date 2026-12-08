#include "ad.hpp"
#include "check.hpp"
#include "interpreter.hpp"
#include "operators.hpp"
#include "finite_difference.hpp"

#include <initializer_list>
#include <string>

namespace {

constexpr int unary = static_cast<int>(type::OP_1);
constexpr int binary = static_cast<int>(type::OP_2);
constexpr int constant = static_cast<int>(type::CONSTANT);
constexpr int variable = static_cast<int>(type::VARIABLE_INDEX);

constexpr double op(op_code code) { return static_cast<int>(code); }

double approximate_leaf_adjoint(polish tree, std::vector<double> x,
                                std::size_t leaf) {
  auto &[types, instances, sizes] = tree;
  std::vector<double> stack(types.size());

  double &value = types[leaf] == constant
                      ? instances[leaf]
                      : x[static_cast<std::size_t>(instances[leaf])];

  return center_difference([&](double trial) {
    value = trial;
    return interpret_stack(tree, x, stack);
  }, value);
}

void check_adjoints(std::string_view name, polish const &tree,
                    std::vector<double> const &x,
                    std::initializer_list<double> expected) {
  auto const &types = std::get<0>(tree);

  std::vector<double> tape(types.size());
  std::vector<double> adjoints(types.size());

  interpret_tape(tree, x, tape);
  backwards(tree, tape, adjoints);

  check_near(adjoints.front(), 1, 0, "root adjoint");

  auto next = expected.begin();
  for (std::size_t i = 0; i < types.size(); ++i) {
    if (types[i] != constant && types[i] != variable)
      continue;

    auto const label = std::string(name) + ", leaf " + std::to_string(i);
    check(next != expected.end(), label + ": missing expected adjoint");
    check_near(adjoints[i], *next++, 1e-12, label + ": analytic adjoint");

    check_near(adjoints[i], approximate_leaf_adjoint(tree, x, i), 1e-8,
               label + ": centered finite difference");
  }
  check(next == expected.end(), "unused expected adjoint");
}

} // namespace

int main() {
  // a*b+c, a=5, b=10, c=15
  check_adjoints("a*b+c",
                 {{binary, binary, constant, constant, constant},  // types
                  {op(op_code::ADD), op(op_code::MUL), 5, 10, 15}, // instancs
                  {5, 3, 1, 1, 1}},                                // sizes
                 {},                                               // variables
                 {10, 5, 1} // expected adjoints
  );

  // a*(b+c), a=2, b=3, c=4
  check_adjoints("a*(b+c)",
                 {{binary, constant, binary, constant, constant},
                  {op(op_code::MUL), 2, op(op_code::ADD), 3, 4},
                  {5, 1, 3, 1, 1}},
                 {}, {7, 2, 2});

  // (a+b)*(c+d), a=2, b=3, c=4, d=5
  check_adjoints(
      "(a+b)*(c+d)",
      {{binary, binary, constant, constant, binary, constant, constant},
       {op(op_code::MUL), op(op_code::ADD), 2, 3, op(op_code::ADD), 4, 5},
       {7, 3, 1, 1, 3, 1, 1}},
      {}, {9, 9, 5, 5});

  // (a*b)/(c-d), a=2, b=3, c=10, d=4
  check_adjoints(
      "(a*b)/(c-d)",
      {{binary, binary, constant, constant, binary, constant, constant},
       {op(op_code::DIV), op(op_code::MUL), 2, 3, op(op_code::SUB), 10, 4},
       {7, 3, 1, 1, 3, 1, 1}},
      {}, {0.5, 1.0 / 3, -1.0 / 6, 1.0 / 6});

  // sin(a*cos(b)), a=2, b=3
  double const cos_b = std::cos(3.0);
  double const outer = std::cos(2 * cos_b);
  check_adjoints("sin(a*cos(b))",
                 {{unary, binary, constant, unary, constant},
                  {op(op_code::SIN), op(op_code::MUL), 2, op(op_code::COS), 3},
                  {5, 4, 1, 2, 1}},
                 {}, {outer * cos_b, -outer * 2 * std::sin(3.0)});

  check_adjoints("log(exp(a))",
                 {{unary, unary, constant},
                  {op(op_code::LOG), op(op_code::EXP), 2.5},
                  {3, 2, 1}},
                 {}, {1});

  // a*x+b, a=2, x=3, b=5; leaf order is a, x, b.
  check_adjoints("a*x+b",
                 {{binary, binary, constant, variable, constant},
                  {op(op_code::ADD), op(op_code::MUL), 2, 0, 5},
                  {5, 3, 1, 1, 1}},
                 {3}, {3, 2, 1});
}
