#include <torch/extension.h>
#include <vector>


template <typename T>
void launch_layernorm_cuda(
    const torch::Tensor& input,
    torch::Tensor& output,
    const torch::Tensor& gamma,
    const torch::Tensor& beta,
    const float epsilon
);


// C++ Forward function
torch::Tensor layernorm_forward(
    const torch::Tensor& input,
    const torch::Tensor& gamma,
    const torch::Tensor& beta,
    const float epsilon
) {
    // Check the validality of input tensors
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device");
    TORCH_CHECK(gamma.is_cuda(), "Gamma tensor must be on CUDA device");
    TORCH_CHECK(beta.is_cuda(), "Beta tensor must be on CUDA device");
    TORCH_CHECK(input.is_contiguous(), "Input tensor must be contiguous");

    // Create the output
    auto output = torch::empty_like(input);

    // This ensures we only call the template specializations that we actually compiled in the .cu file.
    switch (input.scalar_type()) {
        case at::kFloat:
            launch_layernorm_cuda<float>(input, output, gamma, beta, epsilon);
            break;
        case at::kHalf:
            launch_layernorm_cuda<at::Half>(input, output, gamma, beta, epsilon);
            break;
        case at::kBFloat16:
            launch_layernorm_cuda<at::BFloat16>(input, output, gamma, beta, epsilon);
            break;
        default:
            TORCH_CHECK(false, "LKF LayerNorm unsupported data type: ", input.scalar_type());
    }
    return output;
}


// PYBIND11
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &layernorm_forward, "LKF LayerNorm Forward (CUDA)");
}