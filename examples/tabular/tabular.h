#ifndef EXAMPLES_TABULAR_TABULAR_H_
#define EXAMPLES_TABULAR_TABULAR_H_

// A two-class predictor for a CSV file: read it, turn its columns into
// numbers, hold rows out, and compare a linear model with boosted trees.
// https://rayaq.ca/ml-models/preprocessing
// https://rayaq.ca/ml-models/gradient-boosting

#include <cstdint>
#include <istream>
#include <string>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::examples {

struct Table {
  std::vector<std::string> columns;
  std::vector<std::vector<std::string>> rows;  // [row][column]
};

// Comma-separated values with a header row. Fields may be quoted, with ""
// for a quote inside one; spaces around a field are dropped. InvalidArgument for a row of the wrong
// length or a file without rows.
Expected<Table> ReadCsv(std::istream& in);

struct Dataset {
  Tensor x;  // f32 [n, d]; NaN where a number is missing
  Tensor y;  // i32 [n], 0 or 1
  std::vector<std::string> features;
  std::vector<std::string> classes;  // the target's two values, sorted
};

// A column whose filled cells are all numbers becomes one feature. Any other
// becomes one 0/1 feature for each of its values, or is left out if it has
// more than `max_categories` (a name or an id). InvalidArgument if `target`
// is missing, has empty cells, or does not have exactly two values.
Expected<Dataset> MakeDataset(const Table& table, const std::string& target,
                              int max_categories = 20);

struct ModelScore {
  std::string name;
  float accuracy;
  float roc_auc;
};

struct TabularResult {
  std::int64_t train_rows;
  std::int64_t test_rows;
  float majority_accuracy;  // of always guessing the commoner class
  std::vector<ModelScore> models;
};

// Holds out a fifth of each class, fits imputation and scaling on the rest,
// and scores both models on the held-out rows.
Expected<TabularResult> CompareModels(const Dataset& data, std::uint64_t seed);

}  // namespace rml::examples

#endif  // EXAMPLES_TABULAR_TABULAR_H_
