include(FetchContent)
FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
  GIT_SHALLOW TRUE
  FIND_PACKAGE_ARGS NAMES GTest)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(rml_tests
  core/dtype_test.cpp
  core/status_test.cpp
  core/version_test.cpp
)
target_link_libraries(rml_tests PRIVATE rml::rml GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(rml_tests DISCOVERY_TIMEOUT 60)
