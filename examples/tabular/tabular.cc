#include "examples/tabular/tabular.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <istream>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/classical/gradient_boosting.h"
#include "rml/classical/logistic_regression.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/data/preprocessing.h"
#include "rml/data/split.h"
#include "rml/metrics/classification.h"
#include "rml/metrics/ranking.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

std::optional<float> ParseFloat(std::string_view text) {
  // Not std::from_chars: older Apple standard libraries lack it for floats.
  const std::string copy(text);
  char* end = nullptr;
  const float value = std::strtof(copy.c_str(), &end);
  if (copy.empty() || end != copy.c_str() + copy.size() || std::isinf(value)) return std::nullopt;
  return value;
}

std::string Trim(const std::string& text) {
  const std::size_t begin = text.find_first_not_of(" \t");
  if (begin == std::string::npos) return "";
  return text.substr(begin, text.find_last_not_of(" \t") - begin + 1);
}

template <class T>
Tensor TakeRows(const Tensor& from, const std::vector<std::int64_t>& rows) {
  const std::int64_t width = from.numel() / from.shape()[0];
  Shape shape = from.shape().rank() == 1 ? Shape{static_cast<std::int64_t>(rows.size())}
                                         : Shape{static_cast<std::int64_t>(rows.size()), width};
  Tensor out = Tensor::Empty(shape, from.dtype());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    std::copy_n(from.data<T>() + rows[i] * width, width,
                out.data<T>() + static_cast<std::int64_t>(i) * width);
  }
  return out;
}

// The probability of class 1.
Tensor PositiveScores(const Tensor& probabilities) {
  const std::int64_t n = probabilities.shape()[0];
  Tensor scores = Tensor::Empty({n});
  for (std::int64_t i = 0; i < n; ++i) {
    scores.data<float>()[i] = probabilities.data<float>()[2 * i + 1];
  }
  return scores;
}

template <class Model>
Expected<ModelScore> FitAndScore(std::string name, Model model, const Tensor& x_train,
                                 const Tensor& y_train, const Tensor& x_test,
                                 const Tensor& y_test) {
  RML_RETURN_IF_ERROR(model.Fit(x_train, y_train));
  return ModelScore{std::move(name), metrics::Accuracy(y_test, model.Predict(x_test)),
                    metrics::RocAuc(y_test, PositiveScores(model.PredictProba(x_test)))};
}

}  // namespace

Expected<Table> ReadCsv(std::istream& in) {
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  std::vector<std::vector<std::string>> lines;
  std::vector<std::string> fields(1);
  bool quoted = false;
  const auto end_line = [&] {
    if (fields.size() > 1 || !fields[0].empty()) lines.push_back(std::move(fields));
    fields.assign(1, "");
  };
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (quoted) {
      if (c != '"') {
        fields.back() += c;
      } else if (i + 1 < text.size() && text[i + 1] == '"') {
        fields.back() += text[++i];
      } else {
        quoted = false;
      }
    } else if (c == '"') {
      quoted = true;
    } else if (c == ',') {
      fields.emplace_back();
    } else if (c == '\n') {
      end_line();
    } else if (c != '\r') {
      fields.back() += c;
    }
  }
  if (quoted) return InvalidArgumentError("csv: a quoted field never ends");
  end_line();
  if (lines.size() < 2) return InvalidArgumentError("csv: needs a header and at least one row");
  Table table;
  table.columns = std::move(lines.front());
  for (std::string& column : table.columns) column = Trim(column);
  for (std::size_t i = 1; i < lines.size(); ++i) {
    if (lines[i].size() != table.columns.size()) {
      return InvalidArgumentError("csv: row " + std::to_string(i) + " has " +
                                  std::to_string(lines[i].size()) + " fields, the header " +
                                  std::to_string(table.columns.size()));
    }
    for (std::string& field : lines[i]) field = Trim(field);
    table.rows.push_back(std::move(lines[i]));
  }
  return table;
}

Expected<Dataset> MakeDataset(const Table& table, const std::string& target, int max_categories) {
  const auto found = std::find(table.columns.begin(), table.columns.end(), target);
  if (found == table.columns.end()) return InvalidArgumentError("no column named " + target);
  const auto target_column = static_cast<std::size_t>(found - table.columns.begin());
  const auto values_of = [&table](std::size_t column) {
    std::set<std::string> values;
    for (const auto& row : table.rows) values.insert(row[column]);
    return values;
  };

  Dataset data;
  const std::set<std::string> classes = values_of(target_column);
  if (classes.size() != 2 || classes.contains("")) {
    return InvalidArgumentError(target + " must have exactly two values and no empty cells");
  }
  data.classes.assign(classes.begin(), classes.end());

  const auto n = static_cast<std::int64_t>(table.rows.size());
  std::vector<std::vector<float>> features;
  for (std::size_t c = 0; c < table.columns.size(); ++c) {
    if (c == target_column) continue;
    std::vector<float> numbers;
    for (const auto& row : table.rows) {
      const std::optional<float> value = row[c].empty() ? NAN : ParseFloat(row[c]);
      if (!value) break;
      numbers.push_back(*value);
    }
    if (static_cast<std::int64_t>(numbers.size()) == n) {
      data.features.push_back(table.columns[c]);
      features.push_back(std::move(numbers));
      continue;
    }
    const std::set<std::string> values = values_of(c);
    if (static_cast<int>(values.size()) > max_categories) continue;
    for (const std::string& value : values) {
      std::vector<float> is_value;
      for (const auto& row : table.rows) is_value.push_back(row[c] == value ? 1.0f : 0.0f);
      data.features.push_back(table.columns[c] + "=" + value);
      features.push_back(std::move(is_value));
    }
  }
  if (features.empty()) return InvalidArgumentError("no usable feature columns");

  const auto d = static_cast<std::int64_t>(features.size());
  data.x = Tensor::Empty({n, d});
  data.y = Tensor::Empty({n}, DType::kI32);
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j < d; ++j) {
      data.x.data<float>()[i * d + j] =
          features[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
    }
    data.y.data<std::int32_t>()[i] =
        table.rows[static_cast<std::size_t>(i)][target_column] == data.classes[1] ? 1 : 0;
  }
  return data;
}

Expected<TabularResult> CompareModels(const Dataset& data, std::uint64_t seed) {
  // A fifth of each class is held out; fewer than three rows would round to none.
  const std::int32_t* y = data.y.data<std::int32_t>();
  const auto positives = std::count(y, y + data.y.numel(), 1);
  if (std::min<std::int64_t>(positives, data.y.numel() - positives) < 3) {
    return InvalidArgumentError("each class needs at least three rows");
  }
  random::Generator gen(seed);
  const data::Split split = data::StratifiedSplit(data.y, 0.2, gen);
  const Tensor y_train = TakeRows<std::int32_t>(data.y, split.train);
  const Tensor y_test = TakeRows<std::int32_t>(data.y, split.test);
  Tensor x_train = TakeRows<float>(data.x, split.train);
  Tensor x_test = TakeRows<float>(data.x, split.test);

  data::MeanImputer imputer;
  imputer.Fit(x_train);
  x_train = imputer.Transform(x_train);
  x_test = imputer.Transform(x_test);
  data::StandardScaler scaler;
  scaler.Fit(x_train);
  x_train = scaler.Transform(x_train);
  x_test = scaler.Transform(x_test);

  TabularResult result;
  result.train_rows = x_train.shape()[0];
  result.test_rows = x_test.shape()[0];
  const std::int32_t* labels = y_test.data<std::int32_t>();
  const auto ones = std::count(labels, labels + result.test_rows, 1);
  result.majority_accuracy =
      static_cast<float>(std::max<std::int64_t>(ones, result.test_rows - ones)) /
      static_cast<float>(result.test_rows);
  RML_ASSIGN_OR_RETURN(ModelScore linear,
                       FitAndScore("logistic regression", classical::LogisticRegression(), x_train,
                                   y_train, x_test, y_test));
  RML_ASSIGN_OR_RETURN(ModelScore trees,
                       FitAndScore("gradient boosting", classical::GradientBoostingClassifier(),
                                   x_train, y_train, x_test, y_test));
  result.models = {std::move(linear), std::move(trees)};
  return result;
}

}  // namespace rml::examples
