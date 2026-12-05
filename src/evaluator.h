#pragma once

#include <vector>
#include "./dataset.h"

using polish = std::tuple<
    std::vector<int>,    // types  
    std::vector<double>, // instances  
    std::vector<int>     // sizes
>;

struct cpu_evaluator{
    dataset const & m_data;

    // TODO(Architecture): Storing a reference to data. 
    // Could just bind evaluate to data as well.
    // TODO: This could actually be nice, but instead maybe we should store a copy of the data.
    // For each evaluator, a specific alignment of data (f.e. column-major / strided column major, see Operon) could be beneficial 
    // (if the overhead is amortized - which should easily be the case?).
    cpu_evaluator(dataset const & data);
   
    std::vector<double> evaluate_with_gd(std::vector<polish> & population);
    std::vector<double> evaluate(std::vector<polish> const & population);

private: 
    std::optional<double> try_accumulate_gradient(
        std::vector<int>    const & types, 
        std::vector<double> const & instances,
        std::vector<int>    const & sizes,
        std::vector<double>       & gradient_sum,
        auto                        stack
    );
};

struct gpu_evaluator{
    size_t const data_rows, data_cols;

    int    *d_population_types, *d_lengths;
    double *d_population_instances, *d_mse, *d_dataset;

    // buffers for contigous encodings
    // should eliminate the number of cudaMemcpy operations.
    std::vector<int> h_types;
    std::vector<double> h_instances;
    std::vector<int> h_lengths;

    gpu_evaluator(dataset const & data);

    gpu_evaluator(gpu_evaluator const&) = delete;
    gpu_evaluator& operator=(gpu_evaluator const&) = delete;
   
    std::vector<double> evaluate(std::vector<polish> const & population);

    ~gpu_evaluator();
};

