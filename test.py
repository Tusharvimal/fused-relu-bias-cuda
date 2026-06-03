import torch
import fused_relu_bias as F
import torch.utils.benchmark as benchmark

x = torch.randn(1024, device = 'cuda')
bias = torch.randn(1024, device = 'cuda')

out_custom = F.fused_relu_bias(x, bias)

out_ref = torch.relu(x + bias)

print("Max Difference:", (out_custom - out_ref).abs().max().item())
print('Results Match:', torch.allclose(out_custom, out_ref))

t1 = benchmark.Timer(
    stmt = 'torch.relu(x + bias)',
    globals = {"x":x, "bias": bias, "torch": torch}
)

t2 = benchmark.Timer(
    stmt = 'F.fused_relu_bias(x, bias)',
    globals = {"x":x, "bias": bias, "F": F}
)

print("Pytorch", t1.timeit(100))
print("Custom kernel:", t2.timeit(100))