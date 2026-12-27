// tabular: trains and compares two classifiers on a CSV file.
//
//   tabular FILE.csv TARGET_COLUMN [seed]

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

#include "examples/tabular/tabular.h"
#include "rml/core/status.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: tabular FILE.csv TARGET_COLUMN [seed]\n";
    return 2;
  }
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) {
    std::cerr << "tabular: cannot open " << argv[1] << "\n";
    return 1;
  }
  const std::uint64_t seed = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 0;
  const rml::Expected<rml::examples::Table> table = rml::examples::ReadCsv(in);
  if (!table.has_value()) {
    std::cerr << "tabular: " << table.status().ToString() << "\n";
    return 1;
  }
  const rml::Expected<rml::examples::Dataset> data = rml::examples::MakeDataset(*table, argv[2]);
  if (!data.has_value()) {
    std::cerr << "tabular: " << data.status().ToString() << "\n";
    return 1;
  }
  const rml::Expected<rml::examples::TabularResult> result =
      rml::examples::CompareModels(*data, seed);
  if (!result.has_value()) {
    std::cerr << "tabular: " << result.status().ToString() << "\n";
    return 1;
  }
  std::printf("%lld training rows, %lld test rows, %zu features; predicting %s = %s\n",
              static_cast<long long>(result->train_rows), static_cast<long long>(result->test_rows),
              data->features.size(), argv[2], data->classes[1].c_str());
  std::printf("%-20s %9s %9s\n", "model", "accuracy", "roc auc");
  std::printf("%-20s %9.3f %9.3f\n", "always the majority", result->majority_accuracy, 0.5);
  for (const auto& model : result->models) {
    std::printf("%-20s %9.3f %9.3f\n", model.name.c_str(), model.accuracy, model.roc_auc);
  }
  return 0;
}
