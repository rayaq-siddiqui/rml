#ifndef RML_CORE_CHECK_H_
#define RML_CORE_CHECK_H_

// RML_CHECK guards invariants whose violation is a bug in the caller (shape
// mismatch, out-of-bounds index). It aborts with a message instead of
// throwing so it is safe on hot paths. RML_DCHECK compiles away in release.

#include <string_view>

namespace rml::internal {

[[noreturn]] void CheckFailed(const char* expr, std::string_view message, const char* file,
                              int line);

}  // namespace rml::internal

#define RML_CHECK(cond, ...)                                                                    \
  do {                                                                                          \
    if (!(cond)) [[unlikely]]                                                                   \
      ::rml::internal::CheckFailed(#cond, ::std::string_view{__VA_ARGS__}, __FILE__, __LINE__); \
  } while (false)

#ifdef NDEBUG
#define RML_DCHECK(cond, ...) \
  do {                        \
  } while (false)
#else
#define RML_DCHECK(cond, ...) RML_CHECK(cond, __VA_ARGS__)
#endif

#endif  // RML_CORE_CHECK_H_
