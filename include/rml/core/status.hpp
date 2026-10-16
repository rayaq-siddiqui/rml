#pragma once

// Error reporting at API boundaries. Hot paths never throw; functions that can
// fail for reasons outside the caller's control (I/O, malformed files, bad
// configs) return Status or Expected<T>. Programmer errors use RML_CHECK.

#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "rml/core/check.hpp"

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

std::string_view status_code_name(StatusCode code);

class [[nodiscard]] Status {
 public:
  Status() = default;
  Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {}

  static Status ok() { return {}; }

  bool is_ok() const { return code_ == StatusCode::kOk; }
  explicit operator bool() const { return is_ok(); }
  StatusCode code() const { return code_; }
  const std::string& message() const { return message_; }
  std::string to_string() const;

  friend bool operator==(const Status& a, const Status& b) { return a.code_ == b.code_; }

 private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};

inline Status invalid_argument(std::string message) {
  return {StatusCode::kInvalidArgument, std::move(message)};
}
inline Status out_of_range(std::string message) {
  return {StatusCode::kOutOfRange, std::move(message)};
}
inline Status not_found(std::string message) { return {StatusCode::kNotFound, std::move(message)}; }
inline Status io_error(std::string message) { return {StatusCode::kIoError, std::move(message)}; }
inline Status unsupported(std::string message) {
  return {StatusCode::kUnsupported, std::move(message)};
}
inline Status internal_error(std::string message) {
  return {StatusCode::kInternal, std::move(message)};
}

// A value or the Status explaining why there is none. std::expected is C++23;
// this is the subset we need.
template <class T>
class [[nodiscard]] Expected {
 public:
  Expected(T value) : storage_(std::in_place_index<0>, std::move(value)) {}
  Expected(Status status) : storage_(std::in_place_index<1>, std::move(status)) {
    RML_CHECK(!std::get<1>(storage_).is_ok(), "Expected constructed from an OK status");
  }

  bool has_value() const { return storage_.index() == 0; }
  explicit operator bool() const { return has_value(); }

  T& value() & {
    RML_CHECK(has_value(), status().to_string());
    return std::get<0>(storage_);
  }
  const T& value() const& {
    RML_CHECK(has_value(), status().to_string());
    return std::get<0>(storage_);
  }
  T&& value() && {
    RML_CHECK(has_value(), status().to_string());
    return std::get<0>(std::move(storage_));
  }

  T& operator*() & { return value(); }
  const T& operator*() const& { return value(); }
  T&& operator*() && { return std::move(*this).value(); }
  T* operator->() { return &value(); }
  const T* operator->() const { return &value(); }

  Status status() const {
    if (has_value()) return Status::ok();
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

#define RML_CONCAT_INNER(a, b) a##b
#define RML_CONCAT(a, b) RML_CONCAT_INNER(a, b)

#define RML_RETURN_IF_ERROR(expr)                 \
  do {                                            \
    ::rml::Status rml_status_ = (expr);           \
    if (!rml_status_.is_ok()) return rml_status_; \
  } while (false)

#define RML_ASSIGN_OR_RETURN_IMPL(tmp, lhs, expr) \
  auto tmp = (expr);                              \
  if (!tmp.has_value()) return tmp.status();      \
  lhs = std::move(tmp).value()

#define RML_ASSIGN_OR_RETURN(lhs, expr) \
  RML_ASSIGN_OR_RETURN_IMPL(RML_CONCAT(rml_expected_, __LINE__), lhs, expr)
