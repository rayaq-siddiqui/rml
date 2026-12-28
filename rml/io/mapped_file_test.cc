#include "rml/io/mapped_file.h"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

#include "gtest/gtest.h"
#include "rml/core/status.h"

namespace rml::io {
namespace {

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir ? dir : "/tmp") + "/" + name;
}

void WriteFile(const std::string& path, const std::string& contents) {
  std::ofstream out(path, std::ios::binary);
  out << contents;
}

TEST(MappedFileTest, MapsContents) {
  const std::string path = TempPath("mapped.bin");
  WriteFile(path, "hello");
  Expected<std::shared_ptr<const MappedFile>> file = MappedFile::Open(path);
  ASSERT_TRUE(file.has_value()) << file.status().ToString();
  ASSERT_EQ((*file)->size(), 5u);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>((*file)->data()), 5), "hello");
  EXPECT_EQ((*file)->path(), path);
}

TEST(MappedFileTest, PopulateChangesNoBytes) {
  const std::string path = TempPath("populated.bin");
  const std::string contents(100000, 'x');
  WriteFile(path, contents);
  Expected<std::shared_ptr<const MappedFile>> file = MappedFile::Open(path);
  ASSERT_TRUE(file.has_value());
  std::atomic<std::size_t> next{0};
  (*file)->Populate(next);
  (*file)->Populate(next);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>((*file)->data()), (*file)->size()), contents);
}

TEST(MappedFileTest, EmptyFileHasNoBytes) {
  const std::string path = TempPath("empty.bin");
  WriteFile(path, "");
  Expected<std::shared_ptr<const MappedFile>> file = MappedFile::Open(path);
  ASSERT_TRUE(file.has_value());
  EXPECT_EQ((*file)->size(), 0u);
  EXPECT_TRUE((*file)->bytes().empty());
}

TEST(MappedFileTest, MissingFileIsNotFound) {
  Expected<std::shared_ptr<const MappedFile>> file = MappedFile::Open(TempPath("nope.bin"));
  ASSERT_FALSE(file.has_value());
  EXPECT_EQ(file.status().code(), StatusCode::kNotFound);
}

}  // namespace
}  // namespace rml::io
