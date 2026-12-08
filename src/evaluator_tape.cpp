#include <vector>

#include <cassert>
#include <iterator>
#include <cmath>
#include <vector>
#include <span>

#include "./operators.hpp"
#include "./parameters.h"
#include "./dataset.h"

#include "./evaluator.h"
#include "./ad.cpp"

using polish = std::tuple<
    std::vector<int>,    // types  
    std::vector<double>, // instances  
    std::vector<int>     // sizes
>;

// uses a "tape" instead of an stack, since we need primals for reverse mode ad anyways
// taken from Operon.
std::vector<double> interpret(
    std::vector<int>        const & types, 
    std::vector<double>     const & instances,
    std::vector<int>        const & sizes,
    std::span<const double> const & variables
) {
    std::vector<double> tape(sizes[0]);

    for(int index = std::size(types) - 1; index >= 0; --index) {
        switch(types[index]) {
            case static_cast<int>(type::VARIABLE_INDEX): 
            {
                auto variable_index = static_cast<std::size_t>(instances[index]);
                tape[index] = variables[variable_index];
                break;
            }
            case static_cast<int>(type::CONSTANT):
            {
                tape[index] = instances[index];
                break;
            }
            case static_cast<int>(type::OP_1):
            {
                double const v = tape[index + 1];

                switch(static_cast<int>(instances[index])) {
                    case static_cast<int>(op_code::SIN): 
                    {
                        tape[index] = std::sin(v);
                        break;
                    }
                    case static_cast<int>(op_code::COS): 
                    {
                        tape[index] = std::cos(v); 
                        break;
                    }
                    case static_cast<int>(op_code::SQRT):
                    {
                        tape[index] = std::sqrt(v); 
                        break;
                    }
                    case static_cast<int>(op_code::EXP): 
                    {
                        tape[index] = std::exp(v); 
                        break;
                    }
                    case static_cast<int>(op_code::LOG): 
                    {
			tape[index] = std::log(v); 
                        break;
                    }
                    default: 
                        assert(false && "unknown unary operator");

                }
                break;
            }
            case static_cast<int>(type::OP_2):
            {
		auto const left  = index + 1;
		auto const right = left + sizes[left];

                double const v1 = tape[left];
                double const v2 = tape[right];

                switch (static_cast<int>(instances[index])) {
                    case static_cast<int>(op_code::ADD):                 
                        tape[index] = v1 + v2;
                        break;
                    case static_cast<int>(op_code::SUB):                 
                        tape[index] = v1 - v2;
                        break;
                    case static_cast<int>(op_code::MUL):                 
                        tape[index] = v1 * v2;
                        break;
                    case static_cast<int>(op_code::DIV):                 
                        tape[index] = v1 / v2;
                        break;
                    default: 
                        assert(false && "unknown binary operator");
                }

                break;
            }
            default: 
                assert(false && "uknown node type");
        }
    }

    return tape;
}

double interpret(
    polish                  const & candidate, 
    std::span<const double> const & variables, 
    auto                          & stack
) {
    auto const & [types, instances, sizes] = candidate;
    return interpret(types, instances, sizes, variables)[0];
}

cpu_evaluator::cpu_evaluator(dataset const & data) : m_data{data} {};

// TODO: should the std::optional just be a infinity if it goes wrong? 
std::optional<double> cpu_evaluator::try_accumulate_gradient(
    std::vector<int>              const & types, 
    std::vector<double>           const & instances,
    std::vector<int>              const & sizes,
    std::vector<double>                 & gradient_sum, // output
    auto			          stack
) {
    std::size_t const y_index = m_data.cols - 1;
   
    double sse = 0;

    for(auto const & datapoint : m_data.rows_view()) {
        auto const primals  = forward(types, instances, datapoint, stack);
        if (!std::isfinite(primals[0])) return std::nullopt;
        auto const adjoints = backwards(types, instances, sizes, datapoint, primals);

        auto const prediction = primals[0];

        double const y        = datapoint[y_index];
	double const d_parent = 2*(prediction - y);

	sse += (y - prediction) * (y - prediction);
	if (!std::isfinite(sse)) return std::nullopt;

	for (int i = 0; i < sizes[0]; ++i) {
	   if (types[i] != static_cast<int>(type::CONSTANT)) continue;

	   gradient_sum[i] += d_parent * adjoints[i];
	   if (!std::isfinite(gradient_sum[i])) return std::nullopt;
	}
    }

    return sse / m_data.rows;
}

double evaluate_tree(polish const & candidate, dataset const & data, auto & stack, size_t const y_index) {
   // TODO: hopefully don't need a running average here (in case of overflow)
   double ssr = 0;
   for(auto const & datapoint : data.rows_view()) {
       double const prediction = interpret(candidate, datapoint, stack);
       if (!std::isfinite(prediction)) {
         ssr = std::numeric_limits<double>::infinity();
         break;
       }
       double const error  = prediction - datapoint[y_index];
       ssr += error * error;
   }
   double const mse = ssr / data.rows;
   return mse;
}

// TODO: refactor this, probably need a kind of "optimizer"
// for now keep it like this, because we may be able to keep the primals and adjoints in registers
std::vector<double> cpu_evaluator::evaluate_with_gd(std::vector<polish> & population) {
    std::vector<double> results{};

    std::size_t const iterations = 10; 
    double const lr              = 0.001;

    // can reuse the stack (should be unique per thread)
    std::array<double, max_nodes> stack; 
    
    for(auto & candidate : population) {
	// batched gradient descent:
	// MSE = 1/N sum (y - prediction)**2
	// MSE' = 2/N sum (prediction - y) * f'
	// Note: factor 2 is currently in try_accumulate_gradient

        // keep track of the best mse, if we increase the mse, revert the gradient step and return
        double best_mse = std::numeric_limits<double>::infinity();

	auto & [types, instances, sizes] = candidate;
	std::vector<double> previous_instances = instances;  

	for (int i = 0; i < iterations; ++i) {
	    std::vector<double> gradient_sum(sizes[0]); 
	    std::optional<double> opt_current_mse = try_accumulate_gradient(types, instances, sizes, gradient_sum, stack);

	    if (!opt_current_mse || *opt_current_mse > best_mse) {
		// TODO: create a DEBUG_println or similar
		// std::println("encountered infinity, skipping gd");
		instances = previous_instances;
    		break;
	    }

	    best_mse = *opt_current_mse;
	    previous_instances = instances;

	    for (int i = 0; i < sizes[0]; ++i) {
	        if (types[i] != static_cast<int>(type::CONSTANT)) continue;
                instances[i] -= lr * (gradient_sum[i] / m_data.rows);
	    }
	}

	// restore the last iteration if neccessary
	double const last_iteration_mse = evaluate_tree(candidate, m_data, stack, m_data.cols - 1);
        if (!std::isfinite(last_iteration_mse) || best_mse < last_iteration_mse) {
	   instances = previous_instances;
	}
    }

    return evaluate(population);
}

std::vector<double> cpu_evaluator::evaluate(std::vector<polish> const & population) {
    std::vector<double> results{};

    std::size_t const y_index = m_data.cols - 1;

    // can reuse the stack (should be unique per thread)
    std::array<double, max_nodes> stack; 
    for(auto const & candidate : population) {
	double const mse = evaluate_tree(candidate, m_data, stack, y_index);
        results.push_back(mse);
    }

    return results;
}

