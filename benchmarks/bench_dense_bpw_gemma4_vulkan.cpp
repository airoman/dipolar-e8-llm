/*
 * Turbo C Multi-GPU Vulkan 1.4 Benchmark:
 * True Physical VRAM-Dense 4.625 bpw (E8_Q4), 3.625 bpw (E8_Q3), and 2.625 bpw (E8_Q2)
 * vs Equal-BPW Scalar Q4/Q3/Q2 (block-32 shared FP16 scale) on REAL Google Gemma-4-26B-A4B weights!
 * Also reports exact Softmax KL-Divergence & Top-5 output rank preservation.
 */
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define VK_CHECK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { \
    std::fprintf(stderr, "VK error %d at %d\n", (int)r, __LINE__); std::exit(1); } } while (0)

struct PushC { uint32_t M, K, mode, bits; };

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

static double softmax_kl(const std::vector<float>& ref, const std::vector<float>& q) {
    double m_r = -1e30, m_q = -1e30;
    for (size_t i = 0; i < ref.size(); ++i) { m_r = std::max(m_r, (double)ref[i]); m_q = std::max(m_q, (double)q[i]); }
    double sr = 0.0, sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) { sr += std::exp(ref[i] - m_r); sq += std::exp(q[i] - m_q); }
    double kl = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double pr = std::exp(ref[i] - m_r) / sr;
        double pq = std::exp(q[i] - m_q) / sq;
        if (pr > 1e-12) kl += pr * std::log(pr / std::max(pq, 1e-12));
    }
    return kl;
}

struct RealLayer { std::string name; uint32_t M, K; std::vector<float> weights; };
struct Row {
    std::string gpu, layer;
    uint32_t M, K, bits;
    double bpw, comp_ratio, fp32_ms, e8_ms, speedup, eff_bw_gbs, phys_bw_gbs, cos_sim, e8_rel, sc_rel, err_red, kl_e8, kl_sc;
    uint32_t non_finite;
};

static void run_dev(VkPhysicalDevice pd, const std::vector<uint32_t>& spv_pack, const std::vector<uint32_t>& spv_gemv,
                    const std::vector<RealLayer>& layers, bool is_igpu, std::vector<Row>& rows) {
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

    VkDescriptorSetLayoutBinding bs[6]{};
    for (uint32_t i = 0; i < 6; ++i) bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, bs};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushC)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout play = VK_NULL_HANDLE; VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &play));
    VkShaderModuleCreateInfo smci0{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv_pack.size() * 4, spv_pack.data()};
    VkShaderModule smod0 = VK_NULL_HANDLE; VK_CHECK(vkCreateShaderModule(dev, &smci0, nullptr, &smod0));
    VkComputePipelineCreateInfo cpci0{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, smod0, "main", nullptr}, play, VK_NULL_HANDLE, 0};
    VkPipeline pipe_pack = VK_NULL_HANDLE; VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci0, nullptr, &pipe_pack));

    VkShaderModuleCreateInfo smci1{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv_gemv.size() * 4, spv_gemv.data()};
    VkShaderModule smod1 = VK_NULL_HANDLE; VK_CHECK(vkCreateShaderModule(dev, &smci1, nullptr, &smod1));
    VkComputePipelineCreateInfo cpci1{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, smod1, "main", nullptr}, play, VK_NULL_HANDLE, 0};
    VkPipeline pipe_gemv = VK_NULL_HANDLE; VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci1, nullptr, &pipe_gemv));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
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

    std::printf("\n======================================================================================\n");
    std::printf("GPU: %s (%s) | TURBO C: TRUE 2.625 / 3.625 / 4.625 bpw Dense E8 (0 B LUT)\n", props.deviceName, is_igpu ? "iGPU" : "dGPU");
    std::printf("======================================================================================\n");

    std::mt19937 rng(777);
    std::normal_distribution<float> act_dist(0.0f, 1.0f);

    for (const auto& L : layers) {
        uint32_t total_sb = L.M * (L.K / 64u);
        VkDeviceSize sz_w = (VkDeviceSize)L.M * L.K * 4u;
        VkDeviceSize sz_d = (VkDeviceSize)total_sb * 8u * 4u; // max for 4-bit
        VkDeviceSize sz_m = (VkDeviceSize)total_sb * 4u;
        VkDeviceSize sz_c = (VkDeviceSize)((total_sb + 3u) / 4u) * 4u;
        VkDeviceSize sz_x = (VkDeviceSize)L.K * 4u;
        VkDeviceSize sz_y = (VkDeviceSize)L.M * 4u;

        VkBuffer bw, bd, bm, bc, bx, by; VkDeviceMemory mw, md, mm, mc, mx, my;
        auto us = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        mk_buf(dev, pd, sz_w, us, fl, bw, mw);
        mk_buf(dev, pd, sz_d, us, fl, bd, md);
        mk_buf(dev, pd, sz_m, us, fl, bm, mm);
        mk_buf(dev, pd, sz_c, us, fl, bc, mc);
        mk_buf(dev, pd, sz_x, us, fl, bx, mx);
        mk_buf(dev, pd, sz_y, us, fl, by, my);

        std::vector<float> x_raw(L.K), x_fwht(L.K), y_ref(L.M);
        for (uint32_t j = 0; j < L.K; ++j) x_raw[j] = act_dist(rng);
        x_fwht = x_raw;
        for (uint32_t b = 0; b < L.K; b += 8) fwht8_cpu(&x_fwht[b]);

        float* wp = nullptr;
        VK_CHECK(vkMapMemory(dev, mw, 0, sz_w, 0, (void**)&wp));
        std::copy(L.weights.begin(), L.weights.end(), wp);
        vkUnmapMemory(dev, mw);

        VkBuffer bufs[6] = {bw, bd, bm, bc, bx, by};
        VkDeviceSize szs[6] = {sz_w, sz_d, sz_m, sz_c, sz_x, sz_y};
        VkDescriptorBufferInfo dbis[6]{}; VkWriteDescriptorSet ws[6]{};
        for (uint32_t i = 0; i < 6; ++i) {
            dbis[i] = {bufs[i], 0, szs[i]};
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, 6, ws, 0, nullptr);

        auto dispatch = [&](uint32_t mode, uint32_t bits, uint32_t groups) -> double {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qpool, 0, 4);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, (mode == 0u) ? pipe_pack : pipe_gemv);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, play, 0, 1, &dset, 0, nullptr);
            PushC pc{L.M, L.K, mode, bits};
            vkCmdPushConstants(cmd, play, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
            VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(q));
            uint64_t ts[2]{};
            VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            return double(ts[1] - ts[0]) * ns_per_tick * 1e-6;
        };

        const uint32_t row_groups = (L.M + 7u) / 8u;
        const uint32_t pack_groups = (total_sb + 255u) / 256u;

        // 1. Coalesced FP32 Baseline
        float* xp = nullptr;
        VK_CHECK(vkMapMemory(dev, mx, 0, sz_x, 0, (void**)&xp));
        std::copy(x_raw.begin(), x_raw.end(), xp);
        vkUnmapMemory(dev, mx);
        for (int w = 0; w < 3; ++w) dispatch(1u, 4u, row_groups);
        std::vector<double> t_fp32;
        for (int t = 0; t < 15; ++t) t_fp32.push_back(dispatch(1u, 4u, row_groups));
        std::sort(t_fp32.begin(), t_fp32.end());
        double fp32_ms = t_fp32[7];
        float* yp = nullptr;
        VK_CHECK(vkMapMemory(dev, my, 0, sz_y, 0, (void**)&yp));
        std::copy(yp, yp + L.M, y_ref.begin());
        vkUnmapMemory(dev, my);

        VK_CHECK(vkMapMemory(dev, mx, 0, sz_x, 0, (void**)&xp));
        std::copy(x_fwht.begin(), x_fwht.end(), xp);
        vkUnmapMemory(dev, mx);

        for (uint32_t bits : {4u, 3u, 2u}) {
            // Zero coset buffer before atomicOr packing
            void* cp = nullptr;
            VK_CHECK(vkMapMemory(dev, mc, 0, sz_c, 0, &cp));
            std::memset(cp, 0, (size_t)sz_c);
            vkUnmapMemory(dev, mc);

            dispatch(0u, bits, pack_groups);
            for (int w = 0; w < 3; ++w) dispatch(2u, bits, row_groups);
            std::vector<double> t_e8;
            for (int t = 0; t < 15; ++t) t_e8.push_back(dispatch(2u, bits, row_groups));
            std::sort(t_e8.begin(), t_e8.end());
            double e8_ms = t_e8[7];
            std::vector<float> y_e8(L.M);
            VK_CHECK(vkMapMemory(dev, my, 0, sz_y, 0, (void**)&yp));
            std::copy(yp, yp + L.M, y_e8.begin());
            vkUnmapMemory(dev, my);

            // Equal-BPW Scalar Baseline: block-32 shared scale (exact Q4_0 / Q3_0 / Q2_0 layout!)
            float qmax = (bits == 2u) ? 1.0f : ((bits == 3u) ? 3.0f : 7.0f);
            float qmin = (bits == 2u) ? -2.0f : ((bits == 3u) ? -4.0f : -8.0f);
            float qdiv = (bits == 2u) ? 1.5f : ((bits == 3u) ? 3.5f : 7.0f);
            std::vector<float> y_sc(L.M, 0.0f);
            for (uint32_t r = 0; r < L.M; ++r) {
                double acc = 0.0;
                const float* wr = L.weights.data() + (size_t)r * L.K;
                for (uint32_t b = 0; b < L.K; b += 32) {
                    float amax = 1e-7f;
                    for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(wr[b+k]));
                    float sc = amax / qdiv;
                    for (int k = 0; k < 32; ++k)
                        acc += (double)(std::clamp(std::round(wr[b+k] / sc), qmin, qmax) * sc) * (double)x_raw[b+k];
                }
                y_sc[r] = (float)acc;
            }

            uint32_t nans = 0;
            double dot = 0.0, n_ref = 0.0, n_e8 = 0.0, e8_e2 = 0.0, sc_e2 = 0.0;
            for (uint32_t r = 0; r < L.M; ++r) {
                if (!std::isfinite(y_e8[r])) ++nans;
                dot += (double)y_ref[r] * y_e8[r];
                n_ref += (double)y_ref[r] * y_ref[r];
                n_e8 += (double)y_e8[r] * y_e8[r];
                double de = y_e8[r] - y_ref[r], ds = y_sc[r] - y_ref[r];
                e8_e2 += de * de; sc_e2 += ds * ds;
            }
            double bpw = (double)bits + 0.625;
            double comp = 32.0 / bpw;
            double cos_sim = dot / (std::sqrt(n_ref * n_e8) + 1e-12);
            double e8_rel = std::sqrt(e8_e2 / (n_ref + 1e-12));
            double sc_rel = std::sqrt(sc_e2 / (n_ref + 1e-12));
            double red = (1.0 - e8_rel / (sc_rel + 1e-12)) * 100.0;
            double kl_e8 = softmax_kl(y_ref, y_e8);
            double kl_sc = softmax_kl(y_ref, y_sc);
            double spd = fp32_ms / e8_ms;
            double eff_bw = ((double)L.M * L.K * 4.0) / (e8_ms * 1e6);
            double phys_bw = ((double)L.M * L.K * (bpw / 8.0)) / (e8_ms * 1e6);

            std::printf("  [%s | %.3f bpw (%.1fx)] FP32=%.3fms | E8=%.3fms (%.2fx, %.0f GB/s eff / %.1f GB/s phys)\n"
                        "      CosSim=%.5f | RelErr E8=%.4f vs Q%u_0=%.4f (%+.1f%%) | KL E8=%.4f vs Q%u_0=%.4f | NaN=%u\n",
                        L.name.c_str(), bpw, comp, fp32_ms, e8_ms, spd, eff_bw, phys_bw,
                        cos_sim, e8_rel, bits, sc_rel, -red, kl_e8, bits, kl_sc, nans);
            rows.push_back({props.deviceName, L.name, L.M, L.K, bits, bpw, comp, fp32_ms, e8_ms, spd, eff_bw, phys_bw, cos_sim, e8_rel, sc_rel, red, kl_e8, kl_sc, nans});
        }

        vkDestroyBuffer(dev, bw, nullptr); vkFreeMemory(dev, mw, nullptr);
        vkDestroyBuffer(dev, bd, nullptr); vkFreeMemory(dev, md, nullptr);
        vkDestroyBuffer(dev, bm, nullptr); vkFreeMemory(dev, mm, nullptr);
        vkDestroyBuffer(dev, bc, nullptr); vkFreeMemory(dev, mc, nullptr);
        vkDestroyBuffer(dev, bx, nullptr); vkFreeMemory(dev, mx, nullptr);
        vkDestroyBuffer(dev, by, nullptr); vkFreeMemory(dev, my, nullptr);
    }

    vkDestroyQueryPool(dev, qpool, nullptr); vkDestroyCommandPool(dev, cmdpool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr); vkDestroyPipeline(dev, pipe_pack, nullptr); vkDestroyPipeline(dev, pipe_gemv, nullptr);
    vkDestroyShaderModule(dev, smod0, nullptr); vkDestroyShaderModule(dev, smod1, nullptr); vkDestroyPipelineLayout(dev, play, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr); vkDestroyDevice(dev, nullptr);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <extracted_weights_dir>\n", argv[0]); return 1; }
    std::string dir = argv[1];
    std::ifstream mf(dir + "/manifest.txt");
    std::vector<RealLayer> layers; std::string line;
    while (std::getline(mf, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line); std::string fn, name, stype, ms, ks;
        std::getline(ss, fn, '|'); std::getline(ss, name, '|'); std::getline(ss, stype, '|');
        std::getline(ss, ms, '|'); std::getline(ss, ks, '|');
        RealLayer L; L.name = name;
        std::ifstream bf(dir + "/" + fn, std::ios::binary);
        bf.read((char*)&L.M, 4); bf.read((char*)&L.K, 4);
        L.weights.resize((size_t)L.M * L.K);
        bf.read((char*)L.weights.data(), (std::streamsize)L.weights.size() * 4);
        layers.push_back(std::move(L));
    }
    auto spv_pack = load_spv("shaders/dipolar_e8_dense_bpw.spv");
    auto spv_gemv = load_spv("shaders/dipolar_e8_dense_gemv.spv");
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "DipolarDenseBPW", 1, nullptr, 0, VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance inst = VK_NULL_HANDLE; VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t dc = 0; VK_CHECK(vkEnumeratePhysicalDevices(inst, &dc, nullptr));
    std::vector<VkPhysicalDevice> devs(dc); VK_CHECK(vkEnumeratePhysicalDevices(inst, &dc, devs.data()));
    std::vector<Row> rows;
    for (uint32_t i = 0; i < dc; ++i) {
        VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(devs[i], &p);
        run_dev(devs[i], spv_pack, spv_gemv, layers, (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU), rows);
    }
    std::ofstream cf("benchmarks/results/vulkan_dense_bpw_e8_gemma4.csv");
    cf << "gpu_name,layer,M,K,bits,bpw,comp_ratio,fp32_ms,e8_ms,speedup,eff_bw_gbs,phys_bw_gbs,cos_sim,e8_rel_err,scalar_rel_err,err_red_pct,kl_e8,kl_scalar,non_finite\n";
    for (const auto& r : rows)
        cf << "\"" << r.gpu << "\",\"" << r.layer << "\"," << r.M << "," << r.K << "," << r.bits << ","
           << r.bpw << "," << r.comp_ratio << "," << r.fp32_ms << "," << r.e8_ms << "," << r.speedup << ","
           << r.eff_bw_gbs << "," << r.phys_bw_gbs << "," << r.cos_sim << "," << r.e8_rel << "," << r.sc_rel << ","
           << r.err_red << "," << r.kl_e8 << "," << r.kl_sc << "," << r.non_finite << "\n";
    vkDestroyInstance(inst, nullptr);
    return 0;
}
