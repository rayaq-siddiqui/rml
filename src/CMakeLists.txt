add_library(rml
  core/dtype.cpp
  core/status.cpp
  core/version.cpp
)
add_library(rml::rml ALIAS rml)

target_include_directories(rml PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
target_link_libraries(rml PUBLIC rml::options)
target_compile_definitions(rml PRIVATE RML_VERSION="${PROJECT_VERSION}")
