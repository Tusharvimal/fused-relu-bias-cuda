#include <torch/extension.h>

__global__ void fused_relu_bias_kernel(float *input, float *bias, float *output, int n){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n){
        float val = input[i] + bias[i];
        output[i] = val > 0.0f ? val : 0.0f;
    }
}

torch::Tensor fused_relu_bias(torch::Tensor input, torch::Tensor bias){
    auto output = torch::empty_like(input);

    int n = input.numel();
    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    fused_relu_bias_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n
    );

    return output;
}