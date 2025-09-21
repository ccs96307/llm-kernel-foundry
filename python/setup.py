import setuptools

import torch
import torch.utils.cpp_extension


extra_compile_args = {
    "cxx": ["-O3"],
    "nvcc": [
        "-O3",
        "-lineinfo",
    ]
}


setuptools.setup(
    name="lkf",
    version="0.0.1",
    packages=["lkf"],
    ext_modules=[
        torch.utils.cpp_extension.CUDAExtension(
            name="lkf.layernorm_kernel",
            sources=[
                "../src/kernels/layernorm/layernorm.cpp",
                "../src/kernels/layernorm/layernorm_kernel.cu",
            ],
            extra_compile_args=extra_compile_args,
        )
    ],
    cmdclass={
        "build_ext": torch.utils.cpp_extension.BuildExtension,
    },
)
