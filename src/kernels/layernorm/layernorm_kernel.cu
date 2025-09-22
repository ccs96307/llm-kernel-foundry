#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define NUM_THREADS 256


__forceinline__ __device__ float warp_sum_func(float val) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}


// --- KERNEL ---
template <typename T>
__launch_bounds__(NUM_THREADS)
__global__ void LKFLayerNormKernel(const T* __restrict__ input,
                                   T* __restrict__ output,
                                   const T* __restrict__ gamma,
                                   const T* __restrict__ beta,
                                   const float epsilon,
                                   const int H) {
    extern __shared__ float sdata[];

    // IDs
    int tId = threadIdx.x;
    int rowId = blockIdx.x;
    int blockSize = blockDim.x;
    int warpNum = (blockSize + warpSize - 1) / warpSize;
    int warpId = tId / warpSize;
    int laneId = tId % warpSize;

    // --- Shared Memory Partitioning ---
    // The row is now cached as float to ensure all calculations are done in fp32.
    size_t row_bytes = H * sizeof(float);
    
    // Accumulators can now be float as the source data is float.
    int shared_mean_offset = H;
    int shared_var_offset = shared_mean_offset + warpNum;

    // --- PASS 1: Calculate Mean and Var ---
    // Each thread calculates a partial sum and squared in float.
    float local_mean_accum = 0.0f;
    float local_var_accum = 0.0f;
    for (int i = tId; i < H; i += blockSize) {
        float val = static_cast<float>(input[rowId * H + i]);
        sdata[i] = val;
        local_mean_accum += val;
        local_var_accum += val * val;
    }
    
    // Reduce partial sums to get the total sum.
    local_mean_accum = warp_sum_func(local_mean_accum);
    local_var_accum = warp_sum_func(local_var_accum);

    if (laneId == 0) {
        sdata[shared_mean_offset + warpId] = local_mean_accum;
        sdata[shared_var_offset + warpId] = local_var_accum;
    }

    __syncthreads();

    if (warpId == 0) {
        local_mean_accum = (laneId < warpNum) ? sdata[shared_mean_offset + laneId] : 0.0f;
        local_var_accum = (laneId < warpNum) ? sdata[shared_var_offset + laneId] : 0.0f;
        local_mean_accum = warp_sum_func(local_mean_accum);
        local_var_accum = warp_sum_func(local_var_accum);

        if (laneId == 0) {
            float mean = local_mean_accum / H;
            sdata[shared_mean_offset] = mean;
            sdata[shared_var_offset] = (local_var_accum / H) - (mean * mean);
        }
    }

    __syncthreads();

    // --- Final Normalization Step ---
    float mean_f = sdata[shared_mean_offset];
    float var_f = sdata[shared_var_offset];
    float inv_std_f = rsqrtf(var_f + epsilon);

    for (int i = tId; i < H; i += blockSize) {
        // All values are already float, ensuring stable calculation.
        float val_f = sdata[i];
        float gamma_f = static_cast<float>(gamma[i]);
        float beta_f = static_cast<float>(beta[i]);
        
        float normalized_val = (val_f - mean_f) * inv_std_f;
        
        // Cast the final result back to the original datatype T.
        output[rowId * H + i] = static_cast<T>(gamma_f * normalized_val + beta_f);
    }
}


// --- LAUNCHER ---
template <typename T>
void launch_layernorm_cuda(
    const torch::Tensor& input,
    torch::Tensor& output,
    const torch::Tensor& gamma,
    const torch::Tensor& beta,
    const float epsilon
) {
    const int H = input.size(-1);
    const int num_rows = input.numel() / H;

    dim3 threadsPerBlock(NUM_THREADS);
    dim3 blocksPerGrid(num_rows);

    // Update shared memory size to cache the row as float.
    int _warpSize = 32;
    int _warpNum = (threadsPerBlock.x + _warpSize - 1) / _warpSize;
    size_t row_bytes = H * sizeof(float);
    size_t accum_var_bytes = _warpNum * sizeof(float);
    size_t accum_mean_bytes = _warpNum * sizeof(float);
    size_t totalSharedMemBytes = row_bytes + accum_var_bytes + accum_mean_bytes;

    LKFLayerNormKernel<T><<<blocksPerGrid, threadsPerBlock, totalSharedMemBytes>>>(
        (const T*)input.data_ptr(),
        (T*)output.data_ptr(),
        (const T*)gamma.data_ptr(),
        (const T*)beta.data_ptr(),
        epsilon,
        H
    );
}


// --- INSTANTIATION ---
template void launch_layernorm_cuda<at::Half>(const torch::Tensor&, torch::Tensor&, const torch::Tensor&, const torch::Tensor&, float);
template void launch_layernorm_cuda<at::BFloat16>(const torch::Tensor&, torch::Tensor&, const torch::Tensor&, const torch::Tensor&, float);
template void launch_layernorm_cuda<float>(const torch::Tensor&, torch::Tensor&, const torch::Tensor&, const torch::Tensor&, float);
