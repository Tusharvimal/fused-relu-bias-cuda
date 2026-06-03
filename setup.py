from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name = 'fused_relu_bias',
    ext_modules = [
        CUDAExtension(
            name = 'fused_relu_bias',
            sources=['kernel.cu', 'binding.cpp']
        )
    ],
    cmdclass = {'build_ext': BuildExtension}
)