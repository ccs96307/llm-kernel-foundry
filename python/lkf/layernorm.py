import torch
# Directly import the kernel that was built and installed via setup.py
from lkf import layernorm_kernel


class LayerNorm(torch.nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(normalized_shape))
        self.bias = torch.nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        return layernorm_kernel.forward(x, self.weight, self.bias, self.eps)