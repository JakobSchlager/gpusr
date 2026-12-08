#include "./ad.hpp"
#include "./operators.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

void backwards(polish const & tree, std::span<const double> primals, std::span<double> adjoints) {
    auto const & [types, instances, sizes] = tree;
    assert(!types.empty() && primals.size() >= types.size() && adjoints.size() >= types.size());

    std::ranges::fill(adjoints.first(types.size()), 0.0);
    adjoints[0] = 1.0;

    for (std::size_t index = 0; index < types.size(); ++index) {
        double const parent = adjoints[index];
        switch (static_cast<type>(types[index])) {
            case type::OP_1: {
                auto const child = index + 1;
                double const v = primals[child];
                switch (static_cast<op_code>(instances[index])) {
                    case op_code::SIN:  adjoints[child] += parent * std::cos(v); break;
                    case op_code::COS:  adjoints[child] += parent * -std::sin(v); break;
                    case op_code::SQRT: adjoints[child] += parent * (1 / (2 * primals[index])); break;
                    case op_code::EXP:  adjoints[child] += parent * primals[index]; break;
                    case op_code::LOG:  adjoints[child] += parent * (1 / v); break;
                    default: assert(false && "unknown unary operator");
                }
                break;
            }
            case type::OP_2: {
                auto const left = index + 1;
                auto const right = left + sizes[left];
                double const l = primals[left];
                double const r = primals[right];
                switch (static_cast<op_code>(instances[index])) {
                    case op_code::ADD:
                        adjoints[left] += parent;
                        adjoints[right] += parent;
                        break;
                    case op_code::SUB:
                        adjoints[left] += parent;
                        adjoints[right] -= parent;
                        break;
                    case op_code::MUL:
                        adjoints[left] += parent * r;
                        adjoints[right] += parent * l;
                        break;
                    case op_code::DIV:
                        adjoints[left] += parent / r;
                        adjoints[right] -= parent * l / (r * r);
                        break;
                    default: assert(false && "unknown binary operator");
                }
                break;
            }
            case type::CONSTANT:
            case type::VARIABLE_INDEX:
                // Parents have already supplied the leaf adjoints.
                break;
            default:
                assert(false && "unknown node type");
        }
    }
}
