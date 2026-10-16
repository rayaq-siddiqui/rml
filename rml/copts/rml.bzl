"""Build macros that apply rml's warning flags to first-party code only."""

load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library", "cc_test")

RML_COPTS = [
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Wshadow",
    "-Wconversion",
    "-Wno-sign-conversion",
    "-Werror",
]

def rml_cc_library(name, copts = [], **kwargs):
    cc_library(name = name, copts = RML_COPTS + copts, **kwargs)

def rml_cc_binary(name, copts = [], **kwargs):
    cc_binary(name = name, copts = RML_COPTS + copts, **kwargs)

def rml_cc_test(name, srcs = None, deps = [], copts = [], **kwargs):
    """A GoogleTest test; `srcs` defaults to `<name>.cc`."""
    cc_test(
        name = name,
        srcs = srcs or [name + ".cc"],
        copts = RML_COPTS + copts,
        deps = deps + [
            "@googletest//:gtest",
            "@googletest//:gtest_main",
        ],
        **kwargs
    )

def rml_cc_benchmark(name, srcs = None, deps = [], copts = [], **kwargs):
    """A Google Benchmark program; `srcs` defaults to `<name>.cc`.

    Run with `bazel run --config=opt //rml/<module>:<name>`.
    """
    cc_binary(
        name = name,
        srcs = srcs or [name + ".cc"],
        copts = RML_COPTS + copts,
        deps = deps + [
            "@google_benchmark//:benchmark",
            "@google_benchmark//:benchmark_main",
        ],
        testonly = True,
        **kwargs
    )
