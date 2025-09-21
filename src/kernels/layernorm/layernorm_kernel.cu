#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define NUM_THREADS 256
#define LKF_ALIGN_UP(size, align) (((size) + (align) - 1) & ~((align) - 1))

// --- KERNEL ---
template <typename T>
__launch_bounds__(256)
__global__ void LKFLayerNormKernel(const T* __restrict__ input,
                                   T* __restrict__ output,
                                   const T* __restrict__ gamma,
                                   const T* __restrict__ beta,
                                   const float epsilon,
                                   const int H) {
    extern __shared__ char smem[];

    // --- Shared Memory Partitioning ---
    // The row is now cached as float to ensure all calculations are done in fp32.
    size_t row_bytes = H * sizeof(float);
    size_t aligned_row_offset = LKF_ALIGN_UP(row_bytes, sizeof(float));
    
    float* shared_row = reinterpret_cast<float*>(smem);
    // Accumulators can now be float as the source data is float.
    float* partial_accum = reinterpret_cast<float*>(smem + aligned_row_offset);
    float* shared_stats = partial_accum + NUM_THREADS;


    int tId = threadIdx.x;
    int rowIdx = blockIdx.x;
    int blockSize = blockDim.x;

    // Load a row of data from global to shared memory, upcasting to float immediately.
    for (int i = tId; i < H; i += blockDim.x) {
        shared_row[i] = static_cast<float>(input[rowIdx * H + i]);
    }
    __syncthreads();

    // --- PASS 1: Calculate Mean ---
    // Each thread calculates a partial sum in float.
    float local_accum = 0.0f;
    for (int i = tId; i < H; i += blockSize) {
        local_accum += shared_row[i];
    }
    partial_accum[tId] = local_accum;
    __syncthreads();

    // Reduce partial sums to get the total sum.
    for (int offset = blockSize / 2; offset > 0; offset >>= 1) {
        if (tId < offset) {
            partial_accum[tId] += partial_accum[tId + offset];
        }
        __syncthreads();
    }

    // Thread 0 computes the mean.
    if (tId == 0) {
        shared_stats[0] = partial_accum[0] / H;
    }
    __syncthreads();

    // --- PASS 2: Calculate Sum of Squared Differences ---
    // Reset local accumulator for variance calculation.
    local_accum = 0.0f; 
    float mean_val = shared_stats[0]; // Read mean from shared memory.

    for (int i = tId; i < H; i += blockSize) {
        float val = shared_row[i];
        local_accum += (val - mean_val) * (val - mean_val);
    }
    partial_accum[tId] = local_accum;
    __syncthreads();

    // Reduce partial sums of squared differences.
    for (int offset = blockSize / 2; offset > 0; offset >>= 1) {
        if (tId < offset) {
            partial_accum[tId] += partial_accum[tId + offset];
        }
        __syncthreads();
    }

    // Thread 0 computes the variance.
    if (tId == 0) {
        shared_stats[1] = partial_accum[0] / H;
    }
    __syncthreads();

    // --- Final Normalization Step ---
    float mean_f = shared_stats[0];
    float var_f = shared_stats[1];
    float inv_std_f = rsqrtf(var_f + epsilon);

    for (int i = tId; i < H; i += blockSize) {
        // All values are already float, ensuring stable calculation.
        float val_f = shared_row[i];
        float gamma_f = static_cast<float>(gamma[i]);
        float beta_f = static_cast<float>(beta[i]);
        
        float normalized_val = (val_f - mean_f) * inv_std_f;
        
        // Cast the final result back to the original datatype T.
        output[rowIdx * H + i] = static_cast<T>(gamma_f * normalized_val + beta_f);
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
    size_t row_bytes = H * sizeof(float);
    size_t aligned_row_offset = LKF_ALIGN_UP(row_bytes, sizeof(float));
    size_t accum_bytes = NUM_THREADS * sizeof(float);
    size_t stats_bytes = 2 * sizeof(float);
    size_t totalSharedMemBytes = aligned_row_offset + accum_bytes + stats_bytes;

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