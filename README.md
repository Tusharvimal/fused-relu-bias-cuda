# Fused ReLU + Bias CUDA Kernel

Custom CUDA kernel that fuses bias addition and ReLU activation into a single GPU kernel, integrated with PyTorch via pybind11.

## Results
- PyTorch baseline: 17.32 us
- Custom fused kernel: 11.45 us
- **~34% speedup**

## Why faster?
PyTorch executes bias add and ReLU as two separate kernel launches with two global memory read/write cycles. This fused kernel does both in one pass — one read, one write.

## Build
```bash
python setup.py install
```

## Run
```bash
python test.py
```

## Requirements
- CUDA 13.2
- PyTorch nightly (cu132)
- Python 3.11
