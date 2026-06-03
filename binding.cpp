#include <torch/extension.h>

torch::Tensor fused_relu_bias(torch::Tensor input, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("fused_relu_bias", &fused_relu_bias, "Fused ReLU + Bias");
}