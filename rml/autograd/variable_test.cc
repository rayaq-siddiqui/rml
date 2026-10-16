#include "rml/autograd/variable.h"

#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/ops.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::autograd {
namespace {

Variable Leaf(Shape shape, std::initializer_list<float> values) {
  return Variable(Tensor::FromValues(shape, values), /*requires_grad=*/true);
}

TEST(VariableTest, LeafProperties) {
  Variable x = Leaf(Shape{2}, {1, 2});
  EXPECT_TRUE(x.is_leaf());
  EXPECT_TRUE(x.requires_grad());
  EXPECT_EQ(x.grad_fn(), nullptr);
  EXPECT_FALSE(x.grad().defined());
  EXPECT_FALSE(Variable(Tensor::Zeros(Shape{2})).requires_grad());
}

TEST(VariableTest, ChainRuleThroughTwoOps) {
  // y = sum((x * 3)^2), dy/dx = 18 x.
  Variable x = Leaf(Shape{3}, {1, -2, 0.5f});
  Variable y = SumAll(Square(x * 3.0f));
  EXPECT_FLOAT_EQ(y.Item(), 9 + 36 + 2.25f);
  y.Backward();
  EXPECT_TRUE(AllClose(x.grad(), Tensor::FromValues(Shape{3}, {18, -36, 9})));
}

TEST(VariableTest, GraphRecordsNodesAndEdges) {
  Variable a = Leaf(Shape{2}, {1, 2});
  Variable b(Tensor::FromValues(Shape{2}, {3, 4}));
  Variable c = Mul(a, b);
  EXPECT_FALSE(c.is_leaf());
  EXPECT_TRUE(c.requires_grad());
  ASSERT_NE(c.grad_fn(), nullptr);
  EXPECT_EQ(c.grad_fn()->name(), "Mul");
  ASSERT_EQ(c.grad_fn()->next_functions().size(), 2u);
  ASSERT_NE(c.grad_fn()->next_functions()[0], nullptr);
  EXPECT_EQ(c.grad_fn()->next_functions()[0]->name(), "AccumulateGrad");
  EXPECT_EQ(c.grad_fn()->next_functions()[1], nullptr);
}

TEST(VariableTest, OpsOnConstantsRecordNothing) {
  Variable a(Tensor::FromValues(Shape{2}, {1, 2}));
  Variable c = Exp(a);
  EXPECT_TRUE(c.is_leaf());
  EXPECT_FALSE(c.requires_grad());
}

TEST(VariableTest, GradientsFromSeveralPathsAreSummed) {
  // y = x * x + x, dy/dx = 2x + 1; x is used three times.
  Variable x = Leaf(Shape{}, {3});
  Variable y = x * x + x;
  y.Backward();
  EXPECT_FLOAT_EQ(x.grad().Item(), 7);
}

TEST(VariableTest, DiamondGraphRunsEachNodeOnce) {
  // h = 2x feeds two branches that rejoin: y = h^2 + exp(h).
  Variable x = Leaf(Shape{}, {0.5f});
  Variable h = x * 2.0f;
  Variable y = Square(h) + Exp(h);
  y.Backward();
  EXPECT_NEAR(x.grad().Item(), 2 * (2 * 1.0f + std::exp(1.0f)), 1e-5);
}

TEST(VariableTest, BackwardAccumulatesUntilZeroGrad) {
  Variable x = Leaf(Shape{}, {2});
  Square(x).Backward();
  Square(x).Backward();
  EXPECT_FLOAT_EQ(x.grad().Item(), 8);
  x.ZeroGrad();
  EXPECT_FALSE(x.grad().defined());
  Square(x).Backward();
  EXPECT_FLOAT_EQ(x.grad().Item(), 4);
}

TEST(VariableTest, RetainGraphAllowsASecondBackward) {
  Variable x = Leaf(Shape{}, {2});
  Variable y = Square(x);
  y.Backward(/*retain_graph=*/true);
  y.Backward();
  EXPECT_FLOAT_EQ(x.grad().Item(), 8);
}

TEST(VariableTest, SecondBackwardOnAFreedGraphDies) {
  Variable x = Leaf(Shape{}, {2});
  Variable y = Square(x);
  y.Backward();
  EXPECT_DEATH(y.Backward(), "has been freed");
}

TEST(VariableTest, NonScalarBackwardNeedsAGradient) {
  Variable x = Leaf(Shape{2}, {1, 2});
  Variable y = x * 2.0f;
  EXPECT_DEATH(y.Backward(), "one-element");
  y.Backward(Tensor::FromValues(Shape{2}, {1, 10}));
  EXPECT_TRUE(AllClose(x.grad(), Tensor::FromValues(Shape{2}, {2, 20})));
}

TEST(VariableTest, BackwardWithoutGradDies) {
  Variable x(Tensor::Scalar(1));
  EXPECT_DEATH(x.Backward(), "does not require grad");
}

TEST(VariableTest, NoGradGuardStopsRecording) {
  Variable x = Leaf(Shape{}, {2});
  {
    NoGradGuard no_grad;
    EXPECT_FALSE(IsGradEnabled());
    Variable y = Square(x);
    EXPECT_FALSE(y.requires_grad());
    { NoGradGuard nested; }
    EXPECT_FALSE(IsGradEnabled());
  }
  EXPECT_TRUE(IsGradEnabled());
  EXPECT_TRUE(Square(x).requires_grad());
}

TEST(VariableTest, DetachSharesStorageAndCutsTheGraph) {
  Variable x = Leaf(Shape{2}, {1, 2});
  Variable y = x * 2.0f;
  Variable d = y.Detach();
  EXPECT_TRUE(d.is_leaf());
  EXPECT_FALSE(d.requires_grad());
  EXPECT_TRUE(d.value().SharesStorageWith(y.value()));
  // z depends on x only through the detached path, so x gets nothing from it.
  Variable z = SumAll(d * x);
  z.Backward();
  EXPECT_TRUE(AllClose(x.grad(), Tensor::FromValues(Shape{2}, {2, 4})));
}

TEST(VariableTest, HooksSeeAndReplaceGradients) {
  Variable x = Leaf(Shape{}, {3});
  Variable h = x * 2.0f;
  float seen = 0;
  h.RegisterHook([&](const Tensor& g) {
    seen = g.Item();
    return rml::Mul(g, 10.0f);
  });
  x.RegisterHook([](const Tensor& g) { return rml::Add(g, 1.0f); });
  Square(h).Backward();
  EXPECT_FLOAT_EQ(seen, 12);              // d(h^2)/dh = 2h = 12
  EXPECT_FLOAT_EQ(x.grad().Item(), 241);  // 12 * 10 * 2 + 1
}

TEST(VariableTest, RetainGradKeepsANonLeafGradient) {
  Variable x = Leaf(Shape{}, {3});
  Variable h = x * 2.0f;
  h.RetainGrad();
  Variable other = x * 4.0f;
  Square(h).Backward();
  EXPECT_FLOAT_EQ(h.grad().Item(), 12);
  EXPECT_FALSE(other.grad().defined());
}

TEST(VariableTest, SetRequiresGradOnNonLeafDies) {
  Variable x = Leaf(Shape{}, {3});
  Variable y = x * 2.0f;
  EXPECT_DEATH(y.set_requires_grad(false), "non-leaf");
}

TEST(VariableTest, GraphDoesNotOutliveItsOutput) {
  std::weak_ptr<Node> node;
  {
    Variable x = Leaf(Shape{}, {3});
    Variable y = Square(x);
    node = y.grad_fn();
    EXPECT_FALSE(node.expired());
  }
  EXPECT_TRUE(node.expired());
}

}  // namespace
}  // namespace rml::autograd
