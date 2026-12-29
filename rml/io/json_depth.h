#ifndef RML_IO_JSON_DEPTH_H_
#define RML_IO_JSON_DEPTH_H_

// A guard for JSON from untrusted files: nlohmann::json parses any depth with
// its own stack, but copies a value by recursion, so a file of a million "["
// would overflow the call stack.

#include <string_view>

namespace rml::io {

inline constexpr int kMaxJsonDepth = 64;

// Whether arrays and objects in `text` nest at most `max_depth` deep. Works on
// any bytes; whether they are JSON is for the parser to say.
bool JsonDepthWithin(std::string_view text, int max_depth = kMaxJsonDepth);

}  // namespace rml::io

#endif  // RML_IO_JSON_DEPTH_H_
