# One Python frontend, several backends

Status: **planned**. rml today is a C++ library without a Python API. This page is the design the
parity work follows. Only the measurements under "What a first test showed" exist so far.

rml will be one Python library whose computation can run on backends written in different languages.
The first two are C++ (`rml/`) and [Blood](https://github.com/anomalyco/blood), a young compiled
language with ownership checks and built-in SIMD types. Both must give the same answers on the same
tests, which makes rml a direct comparison of the two languages on a whole ML library.

```
your program
    |
python/rml            tensors, gradients, vmap, layers, losses, optimizers, data   (written once)
    |  "run operation X on these arrays"
    +--> C++ backend      rml/            the reference
    +--> Blood backend    backends/blood/
```

## Who does what

**The frontend (Python)** holds everything that can be expressed with other operations: gradient rules,
higher-order derivatives, vmap and jvp, layers, losses, optimizers, schedules, distributions, data
loading. It also owns the arrays, works out result shapes and types, and shares memory with NumPy.
A feature written there works on every backend at once.

**A backend** runs a list of primitive operations: elementwise math, reductions, matrix products,
convolutions, sorting, FFT, decompositions, random numbers. The list should stay in the low hundreds, so
that writing a new backend is possible. An operation becomes a primitive only when building it
from others would be wrong or unusably slow.

**The contract** between them is a small C interface, the same for each backend:

- One schema file lists the primitives: name, inputs, attributes and data types. The Python
  wrappers and the declarations for each backend are generated from it.
- One call runs an operation. It takes the operation's number, its attributes, and a record for each input
  and output (address, data type, shape, strides).
- A backend keeps no memory and no state between calls. The frontend passes the output arrays in.
- Errors come back as a code and a message and become Python exceptions. A backend says which
  primitives and data types it has. Asking for another is an error that names it, never a silent
  switch to a different backend.

The backend is chosen when a program starts, or for a block of code. Arrays are plain memory, so
both backends can read the same one.

## Rules for backends

- The same Python tests run on every backend, against the same framework fixtures and
  tolerances. Random numbers are bit-for-bit equal.
- Backends do not call each other, or an ML or BLAS library. The Blood backend uses only Blood's
  standard library, not its `blas` or `gguf` packages: writing it from scratch is the point.
- The C++ library builds and passes its tests without Blood or Python.
- Blood is pre-alpha and changes without compatibility, so its version is pinned and `main` never
  depends on it to build. Its packages for Linux x86-64 need an AVX2 CPU.
- C++ stays the reference. The existing C++ modules, the LLM engine and the graph runtime remain usable from
  C++, but new parity features are not required to have a separate C++ API.

## What will be compared

`docs/bench/` gets a page for this, with measured numbers only, wins and losses alike: primitives covered,
lines of code, build time, speed on the same algorithm, peak memory, and the bugs that each
language's compiler, sanitizers or run-time checks caught.

## What a first test showed

December 31, 2026, Blood 0.0.28, one thread of a shared Intel Xeon at 2.1 GHz:

- A Blood library loaded into Python with `ctypes` works. A single "run operation X on these
  arrays" function took about 7 microseconds per call from Python on three numbers.
- A matrix product with the same algorithm in both languages (6 x 16 tile, AVX2, packed inputs) gave correct
  results, and Blood took 1.7 to 3.3 times as long as C++ over several noisy runs. The Blood loop
  checks bounds and overflow on each element. Moving the bounds checks outward was not clearly
  faster, so this is open work.
- Building it took under two seconds.
- An array that is too short ended the call with an error code instead of reading past the end.
  Such an error leaks what the call had allocated, so inputs must be checked before work starts.
- Raw addresses need Blood's `Unsafe` service. The backend should turn them into checked slices in
  one small place.

## Example: call Blood from Python

This is the mechanism in small. It needs [Blood](https://github.com/anomalyco/blood#get-started) 0.0.28,
Clang 16 or newer, and NumPy.

```sh
mkdir -p /tmp/dot && cd /tmp/dot
cat > package.blood <<'EOF'
Package {
    name: "dot"
    ffi: Ffi { symbols: ["dot_f32"] }
}
EOF
cat > dot.blood <<'EOF'
/// The dot product of two f32 vectors, callable from C and Python.
namespace dot

@export("dot_f32")
pub fn dot(x: [f32], y: [f32]) -> f32 {
    let sum = 0.0f32
    for i in 0..x.len() { sum += x[i] * y[i] }
    sum
}

test "multiplies and adds" {
    assert dot([1.0f32, 2.0f32, 3.0f32], [4.0f32, 5.0f32, 6.0f32]) == 32.0f32
}
EOF
blood test
blood build dot --release --emit cdylib -o libdot.so
cat > use.py <<'EOF'
import ctypes
import numpy as np

lib = ctypes.CDLL("./libdot.so")
lib.dot_f32.restype = ctypes.c_float


def dot(x, y):
    pointer_and_size = lambda a: (ctypes.c_void_p(a.ctypes.data), ctypes.c_size_t(a.size))
    result = lib.dot_f32(*pointer_and_size(x), *pointer_and_size(y))
    if lib.blood_last_trap_code():
        raise ValueError("y is shorter than x")
    return result


x = np.arange(4, dtype=np.float32)
print(dot(x, x))
try:
    dot(x, x[:2])
except ValueError as error:
    print("error:", error)
EOF
python3 use.py
```

It prints `14.0`, then `error: y is shorter than x`.
