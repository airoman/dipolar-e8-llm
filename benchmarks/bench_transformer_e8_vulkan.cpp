/*
 * Multi-GPU Vulkan 1.4 Benchmark: Llama-3-8B Projection Shapes (4096x4096 & 14336x4096)
 * Compares FP32 GEMV vs Fused 4-bit FWHT-8 + O(8) E8 Dequant-in-Register GEMV (0 B LUT).
 * Measures real hardware ms, speedup, effective memory bandwidth (GB/s), Cosine Similarity,
 * MSE vs Scalar INT4 (with 1% 6-sigma LLM weight outliers), and 0 NaN verification.
 */
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define VK_CHECK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { \
    std::fprintf(stderr, "VK error %d at %d\n", (int)r, __LINE__); std::exit(1); } } while (0)

struct PushC { uint32_t M, K, mode; float eps2; };

static std::vector<uint32_t> load_spv(const char* p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "Cannot open %s\n", p); std::exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> d(sz / 4); f.read((char*)d.data(), sz); return d;
}

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t tb, VkMemoryPropertyFlags fl) {
    VkPhysicalDeviceMemoryProperties mp{}; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((tb & (1u << i)) && (mp.memoryTypes[i].propertyFlags & fl) == fl) return i;
    std::exit(1);
}

static void mk_buf(VkDevice dev, VkPhysicalDevice pd, VkDeviceSize sz, VkBufferUsageFlags u,
                   VkMemoryPropertyFlags fl, VkBuffer& b, VkDeviceMemory& m) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, u, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &b));
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, b, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, find_mem(pd, mr.memoryTypeBits, fl)};
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &m));
    VK_CHECK(vkBindBufferMemory(dev, b, m, 0));
}

static void fwht8_cpu(float* v) {
    float a, b;
    for (int i = 0; i < 8; i += 2) { a = v[i]; b = v[i+1]; v[i] = a+b; v[i+1] = a-b; }
    for (int i = 0; i < 8; i += 4) {
        a = v[i];   b = v[i+2]; v[i]   = a+b; v[i+2] = a-b;
        a = v[i+1]; b = v[i+3]; v[i+1] = a+b; v[i+3] = a-b;
    }
    for (int i = 0; i < 4; ++i) { a = v[i]; b = v[i+4]; v[i] = (a+b)*0.35355339f; v[i+4] = (a-b)*0.35355339f; }
}

struct Row {
    std::string gpu, layer;
    uint32_t M, K;
    double fp32_ms, e8_ms, speedup, eff_bw_gbs, cos_sim, e8_rel_err, int4_rel_err;
    uint32_t non_finite;
};

static void run_dev(VkPhysicalDevice pd, const std::vector<uint32_t>& spv, bool is_igpu, std::vector<Row>& rows) {
    VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(pd, &props);
    uint32_t qc = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qc); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qc, qf.data());
    uint32_t cq = 0;
    for (uint32_t i = 0; i < qc; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { cq = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, cq, 1, &prio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
    VkDevice dev = VK_NULL_HANDLE; VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE; vkGetDeviceQueue(dev, cq, 0, &q);

    VkDescriptorSetLayoutBinding bs[5]{};
    for (uint32_t i = 0; i < 5; ++i) bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, bs};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushC)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout play = VK_NULL_HANDLE; VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &play));
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule smod = VK_NULL_HANDLE; VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &smod));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, smod, "main", nullptr}, play, VK_NULL_HANDLE, 0};
    VkPipeline pipe = VK_NULL_HANDLE; VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool dpool = VK_NULL_HANDLE; VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl};
    VkDescriptorSet dset = VK_NULL_HANDLE; VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkCommandPoolCreateInfo cmdpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, cq};
    VkCommandPool cmdpool = VK_NULL_HANDLE; VK_CHECK(vkCreateCommandPool(dev, &cmdpci, nullptr, &cmdpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE; VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 4, 0};
    VkQueryPool qpool = VK_NULL_HANDLE; VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));
    const double ns_per_tick = props.limits.timestampPeriod;

    struct LayerSpec { const char* name; uint32_t M, K; };
    std::vector<LayerSpec> layers = is_igpu
        ? std::vector<LayerSpec>{{"Llama-3-8B Attn Q/K/V/O (4096x4096)", 4096u, 4096u}}
        : std::vector<LayerSpec>{{"Llama-3-8B Attn Q/K/V/O (4096x4096)", 4096u, 4096u},
                                 {"Llama-3-8B FFN Gate/Up (14336x4096)", 14336u, 4096u}};

    std::printf("\n===========================================================================\n");
    std::printf("GPU: %s (%s) | Llama-3-8B Fused E8-4bit GEMV Benchmark\n", props.deviceName, is_igpu ? "iGPU" : "dGPU");
    std::printf("===========================================================================\n");

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    for (const auto& L : layers) {
        VkDeviceSize sz_w = (VkDeviceSize)L.M * L.K * 4u;
        VkDeviceSize sz_p = (VkDeviceSize)L.M * (L.K / 8u) * 4u;
        VkDeviceSize sz_x = (VkDeviceSize)L.K * 4u;
        VkDeviceSize sz_y = (VkDeviceSize)L.M * 4u;

        VkBuffer bw, bp, bs_b, bx, by;
        VkDeviceMemory mw, mp, ms_m, mx, my;
        // Prefer DEVICE_LOCAL (GDDR7 VRAM on dGPU) if host-visible (ReBAR) else fallback to HOST_VISIBLE
        VkPhysicalDeviceMemoryProperties mp_props{}; vkGetPhysicalDeviceMemoryProperties(pd, &mp_props);
        VkMemoryPropertyFlags fl = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t ti = 0; ti < mp_props.memoryTypeCount; ++ti) {
            auto pf = mp_props.memoryTypes[ti].propertyFlags;
            if ((pf & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                fl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                break;
            }
        }
        auto us = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        mk_buf(dev, pd, sz_w, us, fl, bw, mw);
        mk_buf(dev, pd, sz_p, us, fl, bp, mp);
        mk_buf(dev, pd, sz_p, us, fl, bs_b, ms_m);
        mk_buf(dev, pd, sz_x, us, fl, bx, mx);
        mk_buf(dev, pd, sz_y, us, fl, by, my);

        std::vector<float> x_raw(L.K), x_fwht(L.K), y_ref(L.M), y_int4(L.M, 0.0f);
        for (uint32_t j = 0; j < L.K; ++j) x_raw[j] = nd(rng) * 10.0f;
        x_fwht = x_raw;
        for (uint32_t b = 0; b < L.K; b += 8) fwht8_cpu(&x_fwht[b]);

        float* wp = nullptr;
        VK_CHECK(vkMapMemory(dev, mw, 0, sz_w, 0, (void**)&wp));
        // Realistic LLM weights with 1% 6-sigma outliers
        for (size_t i = 0; i < (size_t)L.M * L.K; ++i) {
            float v = nd(rng);
            if ((i % 101) == 0) v *= 6.0f;
            wp[i] = v;
        }
        // Compute reference Scalar INT4 GEMV error on first 512 rows for honest accuracy comparison
        for (uint32_t r = 0; r < 512u; ++r) {
            double acc = 0.0;
            const float* wr = wp + (size_t)r * L.K;
            for (uint32_t b = 0; b < L.K; b += 8) {
                float amax = 1e-7f;
                for (int k = 0; k < 8; ++k) amax = std::max(amax, std::fabs(wr[b+k]));
                float sc = amax / 7.0f;
                for (int k = 0; k < 8; ++k) {
                    float qv = std::round(wr[b+k] / sc) * sc;
                    acc += (double)qv * (double)x_raw[b+k];
                }
            }
            y_int4[r] = (float)acc;
        }
        vkUnmapMemory(dev, mw);

        VkBuffer bufs[5] = {bw, bp, bs_b, bx, by};
        VkDeviceSize szs[5] = {sz_w, sz_p, sz_p, sz_x, sz_y};
        VkDescriptorBufferInfo dbis[5]{}; VkWriteDescriptorSet ws[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            dbis[i] = {bufs[i], 0, szs[i]};
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, 5, ws, 0, nullptr);

        auto dispatch = [&](uint32_t mode, uint32_t threads) -> double {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qpool, 0, 4);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, play, 0, 1, &dset, 0, nullptr);
            PushC pc{L.M, L.K, mode, 1e-6f};
            vkCmdPushConstants(cmd, play, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            vkCmdDispatch(cmd, (threads + 255u) / 256u, 1, 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(q));
            uint64_t ts[2]{};
            VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            return double(ts[1] - ts[0]) * ns_per_tick * 1e-6;
        };

        // Quantize & pack weights once into E8 4-bit
        dispatch(0u, L.M * (L.K / 8u));

        // 1. Run FP32 baseline with x_raw
        float* xp = nullptr;
        VK_CHECK(vkMapMemory(dev, mx, 0, sz_x, 0, (void**)&xp));
        std::copy(x_raw.begin(), x_raw.end(), xp);
        vkUnmapMemory(dev, mx);
        for (int w = 0; w < 3; ++w) dispatch(1u, L.M);
        std::vector<double> t_fp32;
        for (int t = 0; t < 15; ++t) t_fp32.push_back(dispatch(1u, L.M));
        std::sort(t_fp32.begin(), t_fp32.end());
        float* yp = nullptr;
        VK_CHECK(vkMapMemory(dev, my, 0, sz_y, 0, (void**)&yp));
        std::copy(yp, yp + L.M, y_ref.begin());
        vkUnmapMemory(dev, my);

        // 2. Run Fused E8 4-bit GEMV with x_fwht
        VK_CHECK(vkMapMemory(dev, mx, 0, sz_x, 0, (void**)&xp));
        std::copy(x_fwht.begin(), x_fwht.end(), xp);
        vkUnmapMemory(dev, mx);
        for (int w = 0; w < 3; ++w) dispatch(2u, L.M);
        std::vector<double> t_e8;
        for (int t = 0; t < 15; ++t) t_e8.push_back(dispatch(2u, L.M));
        std::sort(t_e8.begin(), t_e8.end());
        std::vector<float> y_e8(L.M);
        VK_CHECK(vkMapMemory(dev, my, 0, sz_y, 0, (void**)&yp));
        std::copy(yp, yp + L.M, y_e8.begin());
        vkUnmapMemory(dev, my);

        // Accuracy & finiteness verification
        uint32_t nans = 0;
        double dot = 0.0, n_ref = 0.0, n_e8 = 0.0, e8_err2 = 0.0, i4_err2 = 0.0, ref512 = 0.0;
        for (uint32_t r = 0; r < L.M; ++r) {
            if (!std::isfinite(y_e8[r])) ++nans;
            dot += (double)y_ref[r] * y_e8[r];
            n_ref += (double)y_ref[r] * y_ref[r];
            n_e8 += (double)y_e8[r] * y_e8[r];
            if (r < 512u) {
                double de = y_e8[r] - y_ref[r], di = y_int4[r] - y_ref[r];
                e8_err2 += de * de; i4_err2 += di * di; ref512 += (double)y_ref[r] * y_ref[r];
            }
        }
        double cos_sim = dot / (std::sqrt(n_ref * n_e8) + 1e-12);
        double e8_rel = std::sqrt(e8_err2 / (ref512 + 1e-12));
        double i4_rel = std::sqrt(i4_err2 / (ref512 + 1e-12));
        double fp32_ms = t_fp32[7], e8_ms = t_e8[7], spd = fp32_ms / e8_ms;
        // Effective FP32-equivalent bandwidth (4 bytes/weight moved logically)
        double eff_bw = ((double)L.M * L.K * 4.0) / (e8_ms * 1e6);

        std::printf("  [%s]\n    FP32=%.3f ms | E8-4bit=%.3f ms (%.2fx faster, %.1f GB/s eff) | CosSim=%.5f | RelErr E8=%.4f vs INT4=%.4f | NonFinite=%u\n",
                    L.name, fp32_ms, e8_ms, spd, eff_bw, cos_sim, e8_rel, i4_rel, nans);
        rows.push_back({props.deviceName, L.name, L.M, L.K, fp32_ms, e8_ms, spd, eff_bw, cos_sim, e8_rel, i4_rel, nans});

        vkDestroyBuffer(dev, bw, nullptr); vkFreeMemory(dev, mw, nullptr);
        vkDestroyBuffer(dev, bp, nullptr); vkFreeMemory(dev, mp, nullptr);
        vkDestroyBuffer(dev, bs_b, nullptr); vkFreeMemory(dev, ms_m, nullptr);
        vkDestroyBuffer(dev, bx, nullptr); vkFreeMemory(dev, mx, nullptr);
        vkDestroyBuffer(dev, by, nullptr); vkFreeMemory(dev, my, nullptr);
    }

    vkDestroyQueryPool(dev, qpool, nullptr); vkDestroyCommandPool(dev, cmdpool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr); vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, smod, nullptr); vkDestroyPipelineLayout(dev, play, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr); vkDestroyDevice(dev, nullptr);
}

int main() {
    auto spv = load_spv("shaders/dipolar_transformer_e8_gemv.spv");
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "DipolarTransformerE8", 1, nullptr, 0, VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance inst = VK_NULL_HANDLE; VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t dc = 0; VK_CHECK(vkEnumeratePhysicalDevices(inst, &dc, nullptr));
    std::vector<VkPhysicalDevice> devs(dc); VK_CHECK(vkEnumeratePhysicalDevices(inst, &dc, devs.data()));

    std::vector<Row> rows;
    for (uint32_t i = 0; i < dc; ++i) {
        VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(devs[i], &p);
        run_dev(devs[i], spv, (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU), rows);
    }

    std::ofstream cf("benchmarks/results/vulkan_transformer_e8_gemv.csv");
    cf << "gpu_name,layer,M,K,fp32_ms,e8_ms,speedup,eff_bw_gbs,cos_sim,e8_rel_err,int4_rel_err,non_finite\n";
    for (const auto& r : rows)
        cf << "\"" << r.gpu << "\",\"" << r.layer << "\"," << r.M << "," << r.K << ","
           << r.fp32_ms << "," << r.e8_ms << "," << r.speedup << "," << r.eff_bw_gbs << ","
           << r.cos_sim << "," << r.e8_rel_err << "," << r.int4_rel_err << "," << r.non_finite << "\n";
    vkDestroyInstance(inst, nullptr);
    return 0;
}
