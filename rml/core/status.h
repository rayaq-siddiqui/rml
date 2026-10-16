#ifndef RML_CORE_STATUS_H_
#define RML_CORE_STATUS_H_

// Error reporting at API boundaries. Hot paths never throw; functions that can
// fail for reasons outside the caller's control (I/O, malformed files, bad
// configs) return Status or Expected<T>. Programmer errors use RML_CHECK.

#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "rml/core/check.h"

namespace rml {

enum class StatusCode {
  kOk,
  kInvalidArgument,
  kOutOfRange,
  kNotFound,
  kIoError,
  kUnsupported,
  kOutOfMemory,
  kInternal,
};

std::string_view StatusCodeToString(StatusCode code);

class [[nodiscard]] Status {
 public:
  Status() = default;
  Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {}

  bool ok() const { return code_ == StatusCode::kOk; }
  StatusCode code() const { return code_; }
  const std::string& message() const { return message_; }
  std::string ToString() const;

  friend bool operator==(const Status& a, const Status& b) { return a.code_ == b.code_; }

 private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};

inline Status OkStatus() { return {}; }
inline Status InvalidArgumentError(std::string message) {
  return {StatusCode::kInvalidArgument, std::move(message)};
}
inline Status OutOfRangeError(std::string message) {
  return {StatusCode::kOutOfRange, std::move(message)};
}
inline Status NotFoundError(std::string message) {
  return {StatusCode::kNotFound, std::move(message)};
}
inline Status IoError(std::string message) { return {StatusCode::kIoError, std::move(message)}; }
inline Status UnsupportedError(std::string message) {
  return {StatusCode::kUnsupported, std::move(message)};
}
inline Status OutOfMemoryError(std::string message) {
  return {StatusCode::kOutOfMemory, std::move(message)};
}
inline Status InternalError(std::string message) {
  return {StatusCode::kInternal, std::move(message)};
}

// A value or the Status explaining why there is none. std::expected is C++23;
// this is the subset we need.
template <class T>
class [[nodiscard]] Expected {
 public:
  Expected(T value) : storage_(std::in_place_index<0>, std::move(value)) {}
  Expected(Status status) : storage_(std::in_place_index<1>, std::move(status)) {
    RML_CHECK(!std::get<1>(storage_).ok(), "Expected constructed from an OK status");
  }

  bool has_value() const { return storage_.index() == 0; }
  explicit operator bool() const { return has_value(); }

  T& value() & {
    RML_CHECK(has_value(), status().ToString());
    return std::get<0>(storage_);
  }
  const T& value() const& {
    RML_CHECK(has_value(), status().ToString());
    return std::get<0>(storage_);
  }
  T&& value() && {
    RML_CHECK(has_value(), status().ToString());
    return std::get<0>(std::move(storage_));
  }

  T& operator*() & { return value(); }
  const T& operator*() const& { return value(); }
  T&& operator*() && { return std::move(*this).value(); }
  T* operator->() { return &value(); }
  const T* operator->() const { return &value(); }

  Status status() const {
    if (has_value()) return OkStatus();
    return std::get<1>(storage_);
  }

  template <class U>
  T value_or(U&& fallback) const& {
    return has_value() ? std::get<0>(storage_) : static_cast<T>(std::forward<U>(fallback));
  }

 private:
  std::variant<T, Status> storage_;
};

}  // namespace rml

#define RML_INTERNAL_CONCAT_IMPL(a, b) a##b
#define RML_INTERNAL_CONCAT(a, b) RML_INTERNAL_CONCAT_IMPL(a, b)

#define RML_RETURN_IF_ERROR(expr)              \
  do {                                         \
    ::rml::Status rml_status_ = (expr);        \
    if (!rml_status_.ok()) return rml_status_; \
  } while (false)

#define RML_INTERNAL_ASSIGN_OR_RETURN(tmp, lhs, expr) \
  auto tmp = (expr);                                  \
  if (!tmp.has_value()) return tmp.status();          \
  lhs = std::move(tmp).value()

#define RML_ASSIGN_OR_RETURN(lhs, expr) \
  RML_INTERNAL_ASSIGN_OR_RETURN(RML_INTERNAL_CONCAT(rml_expected_, __LINE__), lhs, expr)

#endif  // RML_CORE_STATUS_H_
