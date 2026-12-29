#include "rml/io/mapped_file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "rml/core/status.h"

namespace rml::io {

Expected<std::shared_ptr<const MappedFile>> MappedFile::Open(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    const int err = errno;
    std::string message = "cannot open " + path + ": " + std::strerror(err);
    return err == ENOENT ? NotFoundError(std::move(message)) : IoError(std::move(message));
  }
  struct stat st;
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    return IoError("cannot stat " + path);
  }
  const auto size = static_cast<std::size_t>(st.st_size);
  const std::byte* data = nullptr;
  // mmap of zero bytes fails; an empty file is a valid empty mapping.
  if (size > 0) {
    void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
      ::close(fd);
      return IoError("cannot mmap " + path + ": " + std::strerror(errno));
    }
    data = static_cast<const std::byte*>(p);
  }
  // The mapping stays valid after the descriptor is closed.
  ::close(fd);
  return std::shared_ptr<const MappedFile>(new MappedFile(path, data, size));
}

void MappedFile::Populate(std::atomic<std::size_t>& next) const {
#if defined(__linux__)
  constexpr int kPopulateRead = 22;  // MADV_POPULATE_READ, missing from older headers.
  constexpr std::size_t kStep = std::size_t{16} << 20;
  for (;;) {
    const std::size_t offset = next.fetch_add(kStep);
    if (offset >= size_) return;
    if (::madvise(const_cast<std::byte*>(data_) + offset, std::min(kStep, size_ - offset),
                  kPopulateRead) != 0) {
      return;
    }
  }
#else
  (void)next;
#endif
}

MappedFile::~MappedFile() {
#if defined(__linux__)
  // Letting go of the million pages of a large model takes one thread some
  // 30 ms, which a program that answers one question would spend exiting.
  constexpr std::size_t kLarge = std::size_t{1} << 30;
  if (size_ >= kLarge) {
    constexpr std::size_t kThreads = 4;
    constexpr std::size_t kAlign = std::size_t{2} << 20;
    const std::size_t part = (size_ / kThreads + kAlign - 1) / kAlign * kAlign;
    std::vector<std::thread> threads;
    for (std::size_t from = 0; from < size_; from += part) {
      threads.emplace_back([this, from, part] {
        ::madvise(const_cast<std::byte*>(data_) + from, std::min(part, size_ - from),
                  MADV_DONTNEED);
      });
    }
    for (std::thread& thread : threads) thread.join();
  }
#endif
  if (data_ != nullptr) ::munmap(const_cast<std::byte*>(data_), size_);
}

}  // namespace rml::io
