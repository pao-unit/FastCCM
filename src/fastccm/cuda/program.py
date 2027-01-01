"""
Compiles CUDA C++ at run time and launches it next to PyTorch's own work.

NVRTC, the compiler, comes with the CUDA builds of PyTorch, so FastCCM stays a
pure Python package: no CUDA toolkit and no wheels per CUDA version. NVRTC and
the driver are called through ctypes.
"""
import ctypes
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import torch

from ..utils.runtime import is_oom_error

_OUT_OF_MEMORY = 2  # CUDA_ERROR_OUT_OF_MEMORY
_MAX_THREADS = 0  # CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
_MAX_DYNAMIC_SHARED = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
_MAX_SHARED_OPTIN = 97  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
_SHARED_FOR_ALL = 48 << 10  # bytes of shared memory a block gets without asking for more
_driver_library = None


def _driver():
    global _driver_library
    if _driver_library is None:
        _driver_library = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    return _driver_library


def _check(status, what):
    if not status:
        return
    text = ctypes.c_char_p()
    _driver().cuGetErrorName(status, ctypes.byref(text))
    name = (text.value or b"unknown error").decode()
    if status == _OUT_OF_MEMORY:
        raise RuntimeError(f"{what}: CUDA out of memory ({name})")  # worded for is_oom_error
    raise RuntimeError(f"{what}: {name} ({status})")


def max_shared_bytes(index):
    """Shared memory that one block can have on the CUDA device with this index."""
    torch.cuda.init()
    device, value = ctypes.c_int(), ctypes.c_int()
    _check(_driver().cuDeviceGet(ctypes.byref(device), index), "Finding the CUDA device")
    _check(_driver().cuDeviceGetAttribute(ctypes.byref(value), _MAX_SHARED_OPTIN, device), "Shared memory")
    return value.value


def _nvrtc():
    major = torch.version.cuda.split(".")[0]
    site, prefix = Path(torch.__file__).parents[1], Path(sys.prefix)
    if sys.platform == "win32":
        pattern, default = "nvrtc64_*.dll", f"nvrtc64_{major}0_0.dll"
        folders = [site / "torch" / "lib", prefix / "Library" / "bin"]
    else:
        pattern, default = "libnvrtc[.-]*so*", f"libnvrtc.so.{major}"
        folders = [site / "nvidia" / "cuda_nvrtc" / "lib", site / "nvidia" / f"cu{major}" / "lib",
                   site / "torch" / "lib", prefix / "lib"]
    found = [str(path) for folder in folders for path in sorted(folder.glob(pattern))
             if "builtins" not in path.name]
    for path in [*found, default]:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    raise RuntimeError("NVRTC, the CUDA run-time compiler, was not found")


def _compile(source, options, arch):
    """Code for the GPU architecture `arch` (90 is sm_90)."""
    lib = _nvrtc()
    count = ctypes.c_int()
    lib.nvrtcGetNumSupportedArchs(ctypes.byref(count))
    known = (ctypes.c_int * count.value)()
    lib.nvrtcGetSupportedArchs(known)
    # A GPU newer than this NVRTC gets portable code, which the driver translates.
    native = arch in known
    target = f"sm_{arch}" if native else f"compute_{max(a for a in known if a <= arch)}"

    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    if lib.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"kernels.cu", 0, None, None):
        raise RuntimeError("NVRTC could not read the kernel source")
    try:
        flags = [flag.encode() for flag in (f"-arch={target}", *options)]
        status = lib.nvrtcCompileProgram(program, len(flags), (ctypes.c_char_p * len(flags))(*flags))
        if status:
            lib.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"NVRTC could not compile the kernels: {log.value.decode(errors='replace')}")
        get_size, get = (lib.nvrtcGetCUBINSize, lib.nvrtcGetCUBIN) if native else (lib.nvrtcGetPTXSize, lib.nvrtcGetPTX)
        get_size(program, ctypes.byref(size))
        code = ctypes.create_string_buffer(size.value)
        get(program, code)
        return code.raw
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(program))


def _cache_path(key):
    """Where the code for `key` is kept between processes, or None without a home folder."""
    folder = os.environ.get("FASTCCM_CACHE_DIR")
    if not folder:
        base = os.environ.get("LOCALAPPDATA" if sys.platform == "win32" else "XDG_CACHE_HOME")
        try:
            folder = Path(base or Path.home() / ".cache") / "fastccm"
        except RuntimeError:
            return None
    return Path(folder) / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.bin"


def _store(path, code):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, partial = tempfile.mkstemp(dir=path.parent)
        with os.fdopen(handle, "wb") as file:
            file.write(code)
        os.replace(partial, path)
    except OSError:
        pass  # nowhere to write: the next process compiles again


class Program:
    """The kernels of one source and one set of options, on the current device."""

    def __init__(self, source, options=()):
        torch.cuda.init()
        torch.cuda.current_stream()  # makes PyTorch's context current on this thread
        major, minor = torch.cuda.get_device_capability()
        arch = 10 * major + minor
        self._handle, self._functions = ctypes.c_void_p(), {}
        path = _cache_path("|".join([source, *options, str(arch), torch.version.cuda]))
        if path is not None:
            try:
                self._load(path.read_bytes())
                return
            except OSError:
                pass  # not compiled yet
            except RuntimeError as error:
                if is_oom_error(error):
                    raise
                # A damaged file: compile again and replace it.
        code = _compile(source, options, arch)
        self._load(code)
        if path is not None:
            _store(path, code)

    def _load(self, code):
        _check(_driver().cuModuleLoadData(ctypes.byref(self._handle), code), "Loading the CUDA kernels")

    def _function(self, name):
        function = self._functions.get(name)
        if function is None:
            function = ctypes.c_void_p()
            _check(_driver().cuModuleGetFunction(ctypes.byref(function), self._handle, name.encode()), name)
            self._functions[name] = function
        return function

    def max_threads(self, name):
        """Threads that a block of kernel `name` can have with the registers it takes."""
        value = ctypes.c_int()
        _check(_driver().cuFuncGetAttribute(ctypes.byref(value), _MAX_THREADS, self._function(name)), name)
        return value.value

    def launch(self, name, grid, block, *args, shared=0):
        """
        Queue kernel `name` on PyTorch's current stream.

        `grid` counts blocks along up to three axes, `block` threads per block,
        and `shared` bytes of shared memory per block. Tensors are passed as
        pointers, Python floats as C floats and everything else as a C int.
        """
        if shared > _SHARED_FOR_ALL:
            _check(_driver().cuFuncSetAttribute(self._function(name), _MAX_DYNAMIC_SHARED, shared), name)
        values = [ctypes.c_void_p(arg.data_ptr()) if isinstance(arg, torch.Tensor)
                  else ctypes.c_float(arg) if isinstance(arg, float) else ctypes.c_int(arg) for arg in args]
        pointers = (ctypes.c_void_p * len(values))(
            *[ctypes.cast(ctypes.pointer(value), ctypes.c_void_p) for value in values])
        x, y, z = (*grid, 1, 1)[:3]
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        _check(_driver().cuLaunchKernel(
            self._function(name), x, y, z, block, 1, 1, shared, stream, pointers, None), name)
