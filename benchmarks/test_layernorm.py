import torch
import torch.nn as nn
import torch.utils.benchmark as benchmark

from lkf import layernorm_kernel


class LKFLayerNorm(nn.Module):
    def __init__(
        self, 
        normalized_shape, 
        eps: float = 1e-5, 
        elementwise_affine: bool = True,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.empty(self.normalized_shape, device=device, dtype=dtype))
            self.bias = nn.Parameter(torch.empty(self.normalized_shape, device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.elementwise_affine:
            nn.init.ones_(self.weight)
            nn.init.zeros_(self.bias)

    def forward(self, input: torch.Tensor):
        return layernorm_kernel.forward(
            input, 
            self.weight, 
            self.bias, 
            self.eps,
        )


def run_benchmark(batch_size, seq_len, hidden_size, dtype, device="cuda"):
    print("-" * 60)
    print(f"Benchmarking on shape: ({batch_size}, {seq_len}, {hidden_size}) with dtype: {dtype}")
    print("-" * 60)

    # Input data
    input_tensor = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)
    
    # Init model
    pytorch_ln = nn.LayerNorm(hidden_size, device=device, dtype=dtype)
    lkf_ln = LKFLayerNorm(hidden_size, device=device, dtype=dtype)

    # --- 1. Check validality ---
    print("Running correctness check...")
    with torch.no_grad():
        output_pytorch = pytorch_ln(input_tensor)
        torch.cuda.synchronize()

        output_lkf = lkf_ln(input_tensor)
        torch.cuda.synchronize()

    assert output_pytorch.dtype == output_lkf.dtype

    try:
        torch.testing.assert_close(output_pytorch, output_lkf, rtol=1e-2, atol=1e-2)
        print("✅ Correctness check PASSED!")
    except AssertionError as e:
        print("❌ Correctness check FAILED!")
        print(e)
        return

    # --- 2. Efficiency ---
    print("\nRunning performance benchmark...")
    t0 = benchmark.Timer(
        stmt="pytorch_ln(input_tensor)",
        globals={"pytorch_ln": pytorch_ln, "input_tensor": input_tensor}
    )
    t1 = benchmark.Timer(
        stmt="lkf_ln(input_tensor)",
        globals={"lkf_ln": lkf_ln, "input_tensor": input_tensor}
    )

    print(f"PyTorch LayerNorm: {t0.timeit(100)}")
    print(f"LKF LayerNorm:     {t1.timeit(100)}")
    print("\n")


if __name__ == "__main__":
    run_benchmark(batch_size=16, seq_len=1024, hidden_size=768, dtype=torch.float32)
    run_benchmark(batch_size=16, seq_len=1024, hidden_size=768, dtype=torch.float16)
    run_benchmark(batch_size=4, seq_len=4096, hidden_size=2048, dtype=torch.float16)