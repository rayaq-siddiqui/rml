// Checks the classical models against scikit-learn on the fixtures written by
// tools/make_sklearn_fixtures.py.

#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rml/classical/decision_tree.h"
#include "rml/classical/kmeans.h"
#include "rml/classical/knn.h"
#include "rml/classical/linear_regression.h"
#include "rml/classical/logistic_regression.h"
#include "rml/classical/naive_bayes.h"
#include "rml/classical/pca.h"
#include "rml/classical/svm.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::classical {
namespace {

using nlohmann::json;

const json& Fixtures() {
  static const json* fixtures = [] {
    std::ifstream file("rml/classical/testdata/sklearn.json");
    RML_CHECK(file.good(), "missing rml/classical/testdata/sklearn.json");
    return new json(json::parse(file));
  }();
  return *fixtures;
}

Tensor MatrixTensor(const json& rows) {
  std::vector<float> values;
  for (const json& row : rows) {
    for (const json& v : row) values.push_back(v.get<float>());
  }
  const auto n = static_cast<std::int64_t>(rows.size());
  return Tensor::FromValues<float>(Shape{n, static_cast<std::int64_t>(values.size()) / n}, values);
}

Tensor VectorTensor(const json& v) {
  return Tensor::FromValues<float>(Shape{static_cast<std::int64_t>(v.size())},
                                   v.get<std::vector<float>>());
}

Tensor LabelTensor(const json& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())},
                                          v.get<std::vector<std::int32_t>>());
}

// Every element of `actual` within `tolerance` of `expected` (a nested list).
void ExpectNear(const Tensor& actual, const json& expected, double tolerance) {
  const Tensor want = expected[0].is_array() ? MatrixTensor(expected) : VectorTensor(expected);
  ASSERT_EQ(actual.numel(), want.numel());
  for (std::int64_t i = 0; i < want.numel(); ++i) {
    EXPECT_NEAR(actual.data<float>()[i], want.data<float>()[i], tolerance) << "element " << i;
  }
}

TEST(SklearnFixtureTest, LinearAndRidgeRegression) {
  const json& f = Fixtures()["linear"];
  const Tensor x = MatrixTensor(f["x"]);
  const Tensor y = VectorTensor(f["y"]);
  LinearRegression ols;
  ASSERT_TRUE(ols.Fit(x, y).ok());
  ExpectNear(ols.coef(), f["ols_coef"], 1e-5);
  EXPECT_NEAR(ols.intercept(), f["ols_intercept"].get<double>(), 1e-5);

  LinearRegression::Options options;
  options.l2 = f["ridge_alpha"].get<double>();
  LinearRegression ridge(options);
  ASSERT_TRUE(ridge.Fit(x, y).ok());
  ExpectNear(ridge.coef(), f["ridge_coef"], 1e-5);
  EXPECT_NEAR(ridge.intercept(), f["ridge_intercept"].get<double>(), 1e-5);
}

class LogisticFixtureTest : public testing::TestWithParam<std::string> {};

TEST_P(LogisticFixtureTest, MatchesSklearn) {
  const json& f = Fixtures()[GetParam()];
  const Tensor x = MatrixTensor(f["x"]);
  LogisticRegression::Options options;
  options.c = f["c"].get<double>();
  LogisticRegression model(options);
  ASSERT_TRUE(model.Fit(x, LabelTensor(f["y"])).ok());
  ExpectNear(model.coef(), f["coef"], 1e-4);
  ExpectNear(model.intercept(), f["intercept"], 1e-4);
  ExpectNear(model.PredictProba(x).Slice(0, 0, 5), f["proba"], 1e-5);
}

INSTANTIATE_TEST_SUITE_P(Logistic, LogisticFixtureTest,
                         testing::Values("logistic_binary", "logistic_multinomial"));

TEST(SklearnFixtureTest, Pca) {
  const json& f = Fixtures()["pca"];
  Pca::Options options;
  options.num_components = f["num_components"].get<std::int64_t>();
  Pca pca(options);
  ASSERT_TRUE(pca.Fit(MatrixTensor(f["x"])).ok());
  ExpectNear(pca.explained_variance(), f["explained_variance"], 1e-4);
  ExpectNear(pca.explained_variance_ratio(), f["explained_variance_ratio"], 1e-6);
  ExpectNear(pca.singular_values(), f["singular_values"], 1e-4);
  // Each component is defined up to sign, so compare |cos| between them.
  const Tensor want = MatrixTensor(f["components"]);
  const std::int64_t d = want.dim(1);
  for (std::int64_t c = 0; c < want.dim(0); ++c) {
    double dot = 0;
    for (std::int64_t j = 0; j < d; ++j) {
      dot += pca.components().At<float>({c, j}) * want.At<float>({c, j});
    }
    EXPECT_NEAR(std::abs(dot), 1, 1e-5) << "component " << c;
  }
}

TEST(SklearnFixtureTest, GaussianNaiveBayes) {
  const json& f = Fixtures()["gaussian_nb"];
  const Tensor x = MatrixTensor(f["x"]);
  GaussianNb model;
  ASSERT_TRUE(model.Fit(x, LabelTensor(f["y"])).ok());
  ExpectNear(model.class_prior(), f["class_prior"], 1e-6);
  ExpectNear(model.means(), f["means"], 1e-5);
  ExpectNear(model.variances(), f["variances"], 1e-5);
  ExpectNear(model.PredictProba(x).Slice(0, 0, 5), f["proba"], 1e-5);
}

TEST(SklearnFixtureTest, MultinomialNaiveBayes) {
  const json& f = Fixtures()["multinomial_nb"];
  const Tensor x = MatrixTensor(f["x"]);
  MultinomialNb::Options options;
  options.alpha = f["alpha"].get<double>();
  MultinomialNb model(options);
  ASSERT_TRUE(model.Fit(x, LabelTensor(f["y"])).ok());
  ExpectNear(model.class_log_prior(), f["class_log_prior"], 1e-5);
  ExpectNear(model.feature_log_prob(), f["feature_log_prob"], 1e-5);
  ExpectNear(model.PredictProba(x).Slice(0, 0, 5), f["proba"], 1e-5);
}

TEST(SklearnFixtureTest, NearestNeighbors) {
  const json& f = Fixtures()["knn"];
  const Tensor x = MatrixTensor(f["x"]);
  const Tensor queries = MatrixTensor(f["queries"]);
  NeighborsOptions options;
  options.k = f["classifier_k"].get<int>();
  options.weights = NeighborWeights::kDistance;
  KNeighborsClassifier classifier(options);
  ASSERT_TRUE(classifier.Fit(x, LabelTensor(f["y"])).ok());
  ExpectNear(classifier.PredictProba(queries), f["classifier_proba"], 1e-5);

  options.k = f["regressor_k"].get<int>();
  options.weights = NeighborWeights::kUniform;
  KNeighborsRegressor regressor(options);
  ASSERT_TRUE(regressor.Fit(x, VectorTensor(f["targets"])).ok());
  ExpectNear(regressor.Predict(queries), f["regressor_predictions"], 1e-5);
}

TEST(SklearnFixtureTest, DecisionTreeRegressor) {
  const json& f = Fixtures()["decision_tree_regressor"];
  DecisionTreeRegressor::Options options;
  options.limits.max_depth = f["max_depth"].get<int>();
  options.limits.min_samples_leaf = f["min_samples_leaf"].get<int>();
  DecisionTreeRegressor tree(options);
  ASSERT_TRUE(tree.Fit(MatrixTensor(f["x"]), VectorTensor(f["y"])).ok());
  ExpectNear(tree.Predict(MatrixTensor(f["queries"])), f["predictions"], 1e-5);
}

TEST(SklearnFixtureTest, KMeansInertia) {
  const json& f = Fixtures()["kmeans"];
  KMeans::Options options;
  options.k = f["k"].get<int>();
  options.tolerance = 1e-10;
  KMeans model(options);
  ASSERT_TRUE(model.Fit(MatrixTensor(f["x"])).ok());
  EXPECT_NEAR(model.inertia(), f["inertia"].get<double>(), 1e-3);
}

TEST(SklearnFixtureTest, SupportVectorClassifier) {
  const json& f = Fixtures()["svm"];
  const Tensor x = MatrixTensor(f["x"]);
  for (const json& fit : f["fits"]) {
    const std::string kernel = fit["kernel"].get<std::string>();
    SCOPED_TRACE(kernel);
    SupportVectorClassifier::Options options;
    options.kernel = kernel == "rbf"      ? SupportVectorClassifier::Kernel::kRbf
                     : kernel == "linear" ? SupportVectorClassifier::Kernel::kLinear
                                          : SupportVectorClassifier::Kernel::kPolynomial;
    options.c = fit["c"].get<double>();
    options.gamma = kernel == "rbf" ? 0 : fit["gamma"].get<double>();
    options.degree = fit["degree"].get<int>();
    options.coef0 = fit["coef0"].get<double>();
    options.tolerance = 1e-6;
    SupportVectorClassifier svm(options);
    ASSERT_TRUE(svm.Fit(x, LabelTensor(f["y"])).ok());
    if (kernel == "rbf") {
      EXPECT_NEAR(svm.gamma(), fit["gamma"].get<double>(), 1e-6);
    }
    EXPECT_EQ(svm.support(), fit["support"].get<std::vector<std::int64_t>>());
    EXPECT_NEAR(svm.intercept(), fit["intercept"].get<double>(), 1e-4);
    ExpectNear(svm.DecisionFunction(MatrixTensor(f["queries"])), fit["decision"], 1e-4);
  }
}

}  // namespace
}  // namespace rml::classical
