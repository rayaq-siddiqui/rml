add_library(rml_options INTERFACE)
add_library(rml::options ALIAS rml_options)

target_compile_options(rml_options INTERFACE
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion
  $<$<BOOL:${RML_WERROR}>:-Werror>)

if(RML_SANITIZE)
  target_compile_options(rml_options INTERFACE
    -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(rml_options INTERFACE -fsanitize=address,undefined)
endif()
