#include "rml/core/version.hpp"

#include <gtest/gtest.h>

TEST(Version, MatchesProject) { EXPECT_EQ(rml::version(), "0.1.0"); }
