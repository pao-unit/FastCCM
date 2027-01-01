import sys

from setuptools import Extension, setup

# Optional: without a compiler the install still succeeds, and scoring falls
# back to PyTorch.
flags = ["/O2"] if sys.platform == "win32" else [
    "-O3", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math",
]
extensions = [
    Extension(f"fastccm.{name}", [f"src/fastccm/{name}.c"],
              depends=["src/fastccm/_kernel.h", "src/fastccm/_neighbors.h"],
              optional=True, extra_compile_args=flags)
    for name in ("_fused", "_dcorr")
]
if sys.platform != "win32":  # uses GCC's vector extensions, which MSVC lacks
    extensions.append(Extension(
        "fastccm._smap", ["src/fastccm/_smap.c"], depends=["src/fastccm/_kernel.h"],
        optional=True, extra_compile_args=flags,
        extra_link_args=["-framework", "Accelerate"] if sys.platform == "darwin" else [],
    ))
setup(ext_modules=extensions)
