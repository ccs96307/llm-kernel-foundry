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

// The load_and_convert helper function is correct and remains unchanged.
template<typename T>
__forceinline__ __device__ void load_and_convert(const T* ptr, int idx, float4& out1, float4& out2) {
    if (sizeof(T) == 4) {
        const float4* float_ptr = reinterpret_cast<const float4*>(ptr);
        out1 = float_ptr[idx * 2];
        out2 = float_ptr[idx * 2 + 1];
    }
    else if (sizeof(T) == 2) {
        const int4 raw_data = reinterpret_cast<const int4*>(ptr)[idx];
        const half2* half_vals = reinterpret_cast<const half2*>(&raw_data);
        float2 f2_0 = __half22float2(half_vals[0]);
        float2 f2_1 = __half22float2(half_vals[1]);
        float2 f2_2 = __half22float2(half_vals[2]);
        float2 f2_3 = __half22float2(half_vals[3]);
        out1 = make_float4(f2_0.x, f2_0.y, f2_1.x, f2_1.y);
        out2 = make_float4(f2_2.x, f2_2.y, f2_3.x, f2_3.y);
    }
}


// --- KERNEL ---
template <typename T>
__launch_bounds__(NUM_THREADS)
__global__ void LKFLayerNormKernel(const T* __restrict__ input,
                                   T* __restrict__ output,
                                   const T* __restrict__ gamma,
                                   const T* __restrict__ beta,
                                   const float epsilon,
                                   const int H) { // Receive total element count H
    extern __shared__ char smem_char[];

    // --- Derived Sizes ---
    const int H_vec4 = H / 4;

    // --- IDs ---
    int tId = threadIdx.x;
    int rowId = blockIdx.x;
    int blockSize = blockDim.x;
    int warpNum = blockSize / warpSize;
    int warpId = tId / warpSize;
    int laneId = tId % warpSize;

    // --- Shared Memory Partitioning ---
    float4* smem_input = reinterpret_cast<float4*>(smem_char);
    float4* smem_gamma = smem_input + H_vec4;
    float4* smem_beta  = smem_gamma + H_vec4;
    float* smem_mean_accum = reinterpret_cast<float*>(smem_beta + H_vec4);
    float* smem_var_accum  = smem_mean_accum + warpNum;
    float* smem_final_mean_var = smem_var_accum + warpNum;

    // --- Global Memory Pointers ---
    const T* input_row = input + rowId * H;

    // --- PASS 1: Calculate Mean and Var ---
    float local_mean_accum = 0.0f;
    float local_var_accum = 0.0f;

    const int elements_per_tx = 8;
    const int H_tx = H / elements_per_tx;

    #pragma unroll
    for (int i = tId; i < H_tx; i += blockSize) {
        float4 val1, val2;
        load_and_convert(input_row, i, val1, val2);

        float4 gamma1, gamma2;
        load_and_convert(gamma, i, gamma1, gamma2);
        
        float4 beta1, beta2;
        load_and_convert(beta, i, beta1, beta2);

        smem_input[i*2]   = val1;
        smem_input[i*2+1] = val2;
        smem_gamma[i*2]   = gamma1;
        smem_gamma[i*2+1] = gamma2;
        smem_beta[i*2]    = beta1;
        smem_beta[i*2+1]  = beta2;

        local_mean_accum += val1.x + val1.y + val1.z + val1.w;
        local_mean_accum += val2.x + val2.y + val2.z + val2.w;
        local_var_accum  += val1.x * val1.x + val1.y * val1.y + val1.z * val1.z + val1.w * val1.w;
        local_var_accum  += val2.x * val2.x + val2.y * val2.y + val2.z * val2.z + val2.w * val2.w;
    }
    
    // Reduction
    local_mean_accum = warp_sum_func(local_mean_accum);
    local_var_accum = warp_sum_func(local_var_accum);

    if (laneId == 0) {
        smem_mean_accum[warpId] = local_mean_accum;
        smem_var_accum[warpId] = local_var_accum;
    }
    __syncthreads();

    if (warpId == 0) {
        local_mean_accum = (laneId < warpNum) ? smem_mean_accum[laneId] : 0.0f;
        local_var_accum = (laneId < warpNum) ? smem_var_accum[laneId] : 0.0f;
        local_mean_accum = warp_sum_func(local_mean_accum);
        local_var_accum = warp_sum_func(local_var_accum);

        if (laneId == 0) {
            float mean = local_mean_accum / H;
            float var = (local_var_accum / H) - (mean * mean);
            smem_final_mean_var[0] = mean;
            smem_final_mean_var[1] = var;
        }
    }
    __syncthreads();

    // --- Final Normalization Step ---
    float mean_f = smem_final_mean_var[0];
    float inv_std_f = rsqrtf(smem_final_mean_var[1] + epsilon);
    T* output_row = output + rowId * H;

    for (int i = tId; i < H_vec4; i += blockSize) {
        float4 val_f = smem_input[i];
        float4 gamma_f = smem_gamma[i];
        float4 beta_f = smem_beta[i];
        
        float4 normalized_val;
        normalized_val.x = (val_f.x - mean_f) * inv_std_f;
        normalized_val.y = (val_f.y - mean_f) * inv_std_f;
        normalized_val.z = (val_f.z - mean_f) * inv_std_f;
        normalized_val.w = (val_f.w - mean_f) * inv_std_f;

        T results[4];
        results[0] = static_cast<T>(gamma_f.x * normalized_val.x + beta_f.x);
        results[1] = static_cast<T>(gamma_f.y * normalized_val.y + beta_f.y);
        results[2] = static_cast<T>(gamma_f.z * normalized_val.z + beta_f.z);
        results[3] = static_cast<T>(gamma_f.w * normalized_val.w + beta_f.w);

        if (sizeof(T) == 4) {
            reinterpret_cast<float4*>(output_row)[i] = *reinterpret_cast<float4*>(results);
        } else {
            output_row[i*4 + 0] = results[0];
            output_row[i*4 + 1] = results[1];
            output_row[i*4 + 2] = results[2];
            output_row[i*4 + 3] = results[3];
        }       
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
    // Vectorization for half/bfloat16 now loads 8 elements per transaction
    TORCH_CHECK(H % 8 == 0, "H must be a multiple of 8 for vectorized kernel.");
    const int H_vec4 = H / 4;
    const int num_rows = input.numel() / H;

    dim3 threadsPerBlock(NUM_THREADS);
    dim3 blocksPerGrid(num_rows);

    int _warpSize = 32;
    int _warpNum = (threadsPerBlock.x + _warpSize - 1) / _warpSize;
    
    size_t data_bytes = 3 * H_vec4 * sizeof(float4);
    size_t accum_bytes = 2 * _warpNum * sizeof(float);
    size_t final_bytes = 2 * sizeof(float);
    size_t totalSharedMemBytes = data_bytes + accum_bytes + final_bytes;

    // Pass the total element count H to the kernel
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
