#include "rml/core/check.h"

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace rml::internal {

void CheckFailed(const char* expr, std::string_view message, const char* file, int line) {
  std::fprintf(stderr, "%s:%d: RML_CHECK(%s) failed: %.*s\n", file, line, expr,
               static_cast<int>(message.size()), message.data());
  std::abort();
}

}  // namespace rml::internal
