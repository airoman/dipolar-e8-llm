/*
 * Dipolar E8 LLM v1.1.0 — Native Apple Silicon Metal Benchmark Runner (Mac Mini M1–M4)
 *
 * v1.1.0 Improvements (from real Apple M1 hardware audit):
 *   - Batched single-MTLCommandBuffer timing (eliminates per-iteration waitUntilCompleted CPU-GPU sync overhead)
 *   - Uses hardware Metal GPU timestamps (cb.GPUEndTime - cb.GPUStartTime) when available
 *   - Benchmarks BOTH 4096x4096 (16.8M weights) AND 16384x16384 (268.4M weights, >L2/SLC cache)
 *   - Reports Physical Memory Bandwidth (GB/s) FIRST (never conflated with compression-normalized equiv. FP32 BW)
 *
 * Compile & run on macOS Apple Silicon (Zero Vulkan / Zero MoltenVK required):
 *   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
 *       engine/bench_metal_macmini.mm -o bench_metal_macmini
 *   ./bench_metal_macmini shaders/dipolar_e8_dense_gemv.metal
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct DenseE8Params {
    uint32_t M;
    uint32_t K;
    uint32_t bits;
    float eps;
};

static inline uint16_t fp32_to_fp16(float v) {
    uint32_t x; memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void run_shape(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
                      uint32_t M, uint32_t K, int n_iters) {
    const uint32_t sb_per_row = K >> 6u;
    const uint32_t total_sb = M * sb_per_row;
    std::vector<float> x_host(K);
    for (uint32_t i = 0; i < K; ++i) x_host[i] = sinf((float)i * 0.013f);

    id<MTLBuffer> xBuf = [dev newBufferWithBytes:x_host.data() length:(size_t)K * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> yBuf = [dev newBufferWithLength:(size_t)M * 4 options:MTLResourceStorageModeShared];
    std::vector<uint32_t> meta(total_sb, (uint32_t)fp32_to_fp16(0.05f) | ((uint32_t)fp32_to_fp16(0.05f) << 16u));
    std::vector<uint32_t> coset((total_sb + 3u) >> 2u, 0x55555555u);
    id<MTLBuffer> metaBuf = [dev newBufferWithBytes:meta.data() length:meta.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> cosetBuf = [dev newBufferWithBytes:coset.data() length:coset.size() * 4 options:MTLResourceStorageModeShared];

    printf("\n--- Shape %ux%u (%.1fM weights, batched %d dispatches/cmdbuf, GPU hardware timer) ---\n",
           M, K, ((double)M * K) / 1e6, n_iters);

    for (uint32_t bits : {4u, 3u, 2u}) {
        uint32_t words_per_sb = (bits == 4) ? 8u : ((bits == 3) ? 6u : 4u);
        float bpw = (bits == 4) ? 4.625f : ((bits == 3) ? 3.625f : 2.625f);
        std::vector<uint32_t> wdata((size_t)total_sb * words_per_sb, 0x3A5C7192u);
        id<MTLBuffer> dataBuf = [dev newBufferWithBytes:wdata.data() length:wdata.size() * 4 options:MTLResourceStorageModeShared];
        DenseE8Params p{M, K, bits, 1e-6f};
        MTLSize grid = MTLSizeMake((M + 7u) / 8u, 1, 1);
        MTLSize tg = MTLSizeMake(256, 1, 1);

        // Warmup (5 dispatches in 1 command buffer)
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:dataBuf offset:0 atIndex:0];
            [enc setBuffer:metaBuf offset:0 atIndex:1];
            [enc setBuffer:cosetBuf offset:0 atIndex:2];
            [enc setBuffer:xBuf offset:0 atIndex:3];
            [enc setBuffer:yBuf offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            for (int it = 0; it < 5; ++it) [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        // Batched timing: ALL n_iters dispatches in ONE command buffer (zero per-iter sync overhead!)
        auto t0 = std::chrono::high_resolution_clock::now();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:dataBuf offset:0 atIndex:0];
        [enc setBuffer:metaBuf offset:0 atIndex:1];
        [enc setBuffer:cosetBuf offset:0 atIndex:2];
        [enc setBuffer:xBuf offset:0 atIndex:3];
        [enc setBuffer:yBuf offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        for (int it = 0; it < n_iters; ++it) [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / n_iters;
        double gpu_s = cb.GPUEndTime - cb.GPUStartTime;
        double ms = (gpu_s > 0.0) ? ((gpu_s * 1e3) / n_iters) : wall_ms;

        double phys_bytes = (double)M * K * (bpw / 8.0);
        double fp32_bytes = (double)M * K * 4.0;
        const float* yptr = (const float*)yBuf.contents;
        int nf = 0; for (uint32_t i = 0; i < M; ++i) if (!std::isfinite(yptr[i])) nf++;
        printf("  Dense E8 %.3f bpw (0 B LUT, %5.1f MB) | %.3f ms | Phys BW: %5.1f GB/s | Equiv FP32: %6.1f GB/s | NaN: %d\n",
               bpw, phys_bytes / (1024.0 * 1024.0), ms,
               (phys_bytes / 1e9) / (ms / 1e3), (fp32_bytes / 1e9) / (ms / 1e3), nf);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        NSString* shaderPath = (argc > 1) ? [NSString stringWithUTF8String:argv[1]] : @"shaders/dipolar_e8_dense_gemv.metal";
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:shaderPath encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "Cannot read Metal shader: %s\n", shaderPath.UTF8String); return 1; }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU device found.\n"); return 1; }
        printf("[Metal] Apple Silicon GPU: %s (Unified Memory: %s)\n",
               dev.name.UTF8String, dev.hasUnifiedMemory ? "YES" : "NO");

        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"dipolar_e8_dense_gemv_metal"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        run_shape(dev, queue, pso, 4096, 4096, 50);
        run_shape(dev, queue, pso, 16384, 16384, 20);
    }
    return 0;
}
