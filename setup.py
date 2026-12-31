import sys

from setuptools import Extension, setup

# Optional: without a compiler the install still succeeds, and simplex scoring
# falls back to PyTorch.
flags = ["/O2"] if sys.platform == "win32" else [
    "-O3", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math",
]
setup(ext_modules=[
    Extension("fastccm._fused", ["src/fastccm/_fused.c"], optional=True, extra_compile_args=flags),
])
