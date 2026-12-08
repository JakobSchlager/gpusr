#include "./interpreter.hpp"
#include "./operators.hpp"

#include <cassert>
#include <cmath>
#include <limits>

namespace {

double unary(op_code op, double v) {
    switch (op) {
        case op_code::SIN:  return std::sin(v);
        case op_code::COS:  return std::cos(v);
        case op_code::SQRT: return std::sqrt(v);
        case op_code::EXP:  return std::exp(v);
        case op_code::LOG:  return std::log(v);
        default: assert(false && "unknown unary operator");
    }
    return std::numeric_limits<double>::quiet_NaN();
}

double binary(op_code op, double left, double right) {
    switch (op) {
        case op_code::ADD: return left + right;
        case op_code::SUB: return left - right;
        case op_code::MUL: return left * right;
        case op_code::DIV: return left / right;
        default: assert(false && "unknown binary operator");
    }
    return std::numeric_limits<double>::quiet_NaN();
}

} // namespace

double interpret_tape(polish const & tree, std::span<const double> variables, std::span<double> tape) {
    auto const & [types, instances, sizes] = tree;
    assert(!types.empty() && tape.size() >= types.size());

    for (std::size_t end = types.size(); end > 0; --end) {
        auto const index = end - 1;
        switch (static_cast<type>(types[index])) {
            case type::VARIABLE_INDEX:
                tape[index] = variables[static_cast<std::size_t>(instances[index])];
                break;
            case type::CONSTANT:
                tape[index] = instances[index];
                break;
            case type::OP_1:
                tape[index] = unary(static_cast<op_code>(instances[index]), tape[index + 1]);
                break;
            case type::OP_2: {
                auto const left = index + 1;
                auto const right = left + sizes[left];
                tape[index] = binary(static_cast<op_code>(instances[index]), tape[left], tape[right]);
                break;
            }
            default:
                assert(false && "unknown node type");
                return std::numeric_limits<double>::quiet_NaN();
        }
    }

    return tape.front();
}

double interpret_stack(polish const & tree, std::span<const double> variables, std::span<double> stack) {
    auto const & [types, instances, sizes] = tree;
    assert(!types.empty() && stack.size() >= types.size());

    std::size_t sp = 0;
    for (std::size_t end = types.size(); end > 0; --end) {
        auto const index = end - 1;
        switch (static_cast<type>(types[index])) {
            case type::VARIABLE_INDEX:
                stack[sp++] = variables[static_cast<std::size_t>(instances[index])];
                break;
            case type::CONSTANT:
                stack[sp++] = instances[index];
                break;
            case type::OP_1:
                assert(sp >= 1);
                stack[sp - 1] = unary(static_cast<op_code>(instances[index]), stack[sp - 1]);
                break;
            case type::OP_2: {
                assert(sp >= 2);
                double const left = stack[--sp];
                double const right = stack[--sp];
                stack[sp++] = binary(static_cast<op_code>(instances[index]), left, right);
                break;
            }
            default:
                assert(false && "unknown node type");
                return std::numeric_limits<double>::quiet_NaN();
        }
    }

    assert(sp == 1);
    return stack.front();
}
