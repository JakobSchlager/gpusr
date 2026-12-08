#pragma once

#include <algorithm>
#include <vector>
#include <mdspan>
#include <cstddef>
#include <ranges>
#include <span>
#include <utility>

#include "dataset.h"

struct dataset_column_major {
	std::vector<double> data;
	std::size_t 	    rows;
	std::size_t 	    cols;

	// TODO: experimental
	static dataset_column_major from_dataset(dataset const & data) {
	     dataset_column_major column_store { .rows = data.rows, .cols = data.cols };
	     column_store.data.resize(column_store.cols * column_store.rows);

	     auto const rows = data.view();
	     for (std::size_t col = 0; col < data.cols; ++col) {
		     for (std::size_t row = 0; row < data.rows; ++row) {
			     column_store.data[col * data.rows + row] = rows[row, col];
		     }
	     }

	     return column_store;
	}

	auto view(std::size_t const start, std::size_t const width) const {
		std::mdspan<const double, std::dextents<std::size_t, 2>, std::layout_left> matrix(data.data(), rows, cols);

		std::size_t end = std::min(start + width, rows);
		return std::submdspan(matrix, std::pair{start, end}, std::full_extent); 
	}
};
