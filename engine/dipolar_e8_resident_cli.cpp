/*
 * Dipolar E8 LLM v1.2.0 — Scenario B (1-Submit/Token GPU-Resident Vulkan 1.1+) CLI Runner
 *
 * Supports:
 *   --selftest        Deterministic CPU packer/unpacker + FWHT-64 involution check (0 NaN)
 *   --gpu-selftest    LIVE Vulkan 1.1+ GPU shader dispatch (dipolar_e8_dense_gemv.spv) vs CPU FP32 reference!
 *   --gguf <path>     Live 1-submit/token GPU-resident chat (Q8_0 or F32 GGUF; --fwht 64 or 0)
 */
#include "dipolar_e8_gpu_resident.hpp"
#include <iostream>
#include <sstream>

static std::string to_hex(const std::string& s) {
    static const char* hd = "0123456789abcdef";
    std::string o; o.reserve(s.size() * 2);
    for (unsigned char c : s) { o.push_back(hd[c >> 4]); o.push_back(hd[c & 15]); }
    return o;
}

static std::string from_hex(const std::string& h) {
    std::string o; o.reserve(h.size() / 2);
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    for (size_t i = 0; i + 1 < h.size(); i += 2) o.push_back((char)((hv(h[i]) << 4) | hv(h[i + 1])));
    return o;
}

static std::vector<uint32_t> read_spv(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open SPV: %s\n", p.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read((char*)code.data(), (std::streamsize)sz);
    return code;
}

static std::vector<float> unpack_e8_ref(const dipolar::PackedE8& pm, bool use_fwht64) {
    std::vector<float> out((size_t)pm.M * pm.K);
    uint32_t sb_per_row = pm.K >> 6u;
    uint32_t words_per_sb = (pm.bits == 4) ? 8u : ((pm.bits == 3) ? 6u : 4u);
    int bias = (pm.bits == 4) ? 8 : ((pm.bits == 3) ? 4 : 2);
    for (uint32_t row = 0; row < pm.M; ++row) {
        float* dst = out.data() + (size_t)row * pm.K;
        uint32_t rbase = row * (sb_per_row * words_per_sb);
        for (uint32_t sb = 0; sb < sb_per_row; ++sb) {
            uint32_t gsb = row * sb_per_row + sb;
            float sc0 = dipolar::fp16_to_fp32((uint16_t)(pm.meta[gsb] & 0xFFFFu));
            float sc1 = dipolar::fp16_to_fp32((uint16_t)(pm.meta[gsb] >> 16u));
            uint32_t cmask = (pm.coset[gsb >> 2u] >> ((gsb & 3u) * 8u)) & 0xFFu;
            uint32_t qv[64]{};
            if (pm.bits == 4u) {
                for (uint32_t b = 0; b < 8u; ++b) {
                    uint32_t pk = pm.data[rbase + b * sb_per_row + sb];
                    for (uint32_t i = 0; i < 8u; ++i) qv[b * 8u + i] = (pk >> (i * 4u)) & 0xFu;
                }
            } else if (pm.bits == 2u) {
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t pk = pm.data[rbase + w * sb_per_row + sb];
                    for (uint32_t i = 0; i < 16u; ++i) qv[w * 16u + i] = (pk >> (i * 2u)) & 3u;
                }
            } else {
                uint32_t w6[6];
                for (uint32_t w = 0; w < 6u; ++w) w6[w] = pm.data[rbase + w * sb_per_row + sb];
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint32_t bp = i * 3u, wi = bp >> 5u, bo = bp & 31u;
                    uint32_t v = (w6[wi] >> bo);
                    if (bo > 29u) v |= (w6[wi + 1u] << (32u - bo));
                    qv[i] = v & 7u;
                }
            }
            float* block = dst + (size_t)sb * 64u;
            for (uint32_t i = 0; i < 64u; ++i) {
                uint32_t blk = i >> 3u;
                float sc = (blk < 4u) ? sc0 : sc1;
                float hoff = ((cmask & (1u << blk)) != 0u) ? 0.5f : 0.0f;
                block[i] = ((float)((int)qv[i] - bias) + hoff) * sc;
            }
            if (use_fwht64) {
                dipolar::fwht64_forward(block, 0ULL);
                for (uint32_t i = 0; i < 64u; ++i)
                    if ((dipolar::FWHT64_SIGN_MASK >> i) & 1ULL) block[i] = -block[i];
            }
        }
    }
    return out;
}

static int run_cpu_selftest() {
    const uint32_t M = 64, K = 128;
    std::vector<float> W(M * K), x(K), y_ref(M);
    for (uint32_t i = 0; i < M * K; ++i) W[i] = sinf((float)i * 0.137f) * 0.5f + cosf((float)i * 0.041f) * 0.3f;
    for (uint32_t r = 0; r < M; ++r) W[r * K + (r * 7u) % K] *= 8.0f;
    for (uint32_t i = 0; i < K; ++i) x[i] = cosf((float)i * 0.073f);
    for (uint32_t r = 0; r < M; ++r) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < K; ++j) acc += W[r * K + j] * x[j];
        y_ref[r] = acc;
    }

    std::vector<float> x_rt = x;
    for (uint32_t off = 0; off < K; off += 64u) {
        dipolar::fwht64_forward(x_rt.data() + off, dipolar::FWHT64_SIGN_MASK);
        dipolar::fwht64_forward(x_rt.data() + off, 0ULL);
        for (uint32_t i = 0; i < 64u; ++i)
            if ((dipolar::FWHT64_SIGN_MASK >> i) & 1ULL) x_rt[off + i] = -x_rt[off + i];
    }
    float max_err = 0.0f;
    for (uint32_t i = 0; i < K; ++i) max_err = std::max(max_err, fabsf(x_rt[i] - x[i]));
    printf("[CPU Packer Selftest] FWHT-64 RHT involution max error = %.3e (max 1e-5)\n", max_err);
    if (max_err > 1e-5f) return 1;

    for (bool fw : {false, true}) {
        for (uint32_t bits : {4u, 3u}) {
            auto pm = dipolar::pack_dense_e8(W.data(), M, K, bits, fw);
            auto Wq = unpack_e8_ref(pm, fw);
            double dot = 0.0, nr = 0.0, nq = 0.0;
            int nf = 0;
            for (uint32_t r = 0; r < M; ++r) {
                float acc = 0.0f;
                for (uint32_t j = 0; j < K; ++j) acc += Wq[r * K + j] * x[j];
                if (!std::isfinite(acc)) nf++;
                dot += (double)y_ref[r] * acc;
                nr += (double)y_ref[r] * y_ref[r];
                nq += (double)acc * acc;
            }
            double cos_sim = dot / (sqrt(nr * nq) + 1e-12);
            double min_cos = (bits == 4u) ? 0.990 : 0.940;
            printf("[CPU Packer Selftest] Dense E8 %u-bit (FWHT=%2u, 64x128) | CosSim=%.5f (min %.3f) | NaN=%d\n",
                   bits, fw ? 64u : 0u, cos_sim, min_cos, nf);
            if (nf != 0 || cos_sim < min_cos) return 1;
        }
    }
    printf("[CPU Packer Selftest] PASS (run --gpu-selftest to verify live Vulkan SPIR-V GPU dispatch).\n");
    return 0;
}

// REAL Live Vulkan 1.1+ GPU Dispatch Selftest (works on hardware GPUs AND Mesa Lavapipe in CI!)
static int run_gpu_selftest(int gpu_idx, const std::string& gemv_spv_path) {
    auto gemv_code = read_spv(gemv_spv_path);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "DipolarGPUSelftest"; app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { fprintf(stderr, "[GPU Selftest] vkCreateInstance failed!\n"); return 1; }
    uint32_t gcnt = 0; vkEnumeratePhysicalDevices(inst, &gcnt, nullptr);
    if (gcnt == 0) { fprintf(stderr, "[GPU Selftest] No Vulkan devices found!\n"); return 1; }
    std::vector<VkPhysicalDevice> gpus(gcnt); vkEnumeratePhysicalDevices(inst, &gcnt, gpus.data());
    if (gpu_idx < 0 || gpu_idx >= (int)gcnt) gpu_idx = 0;
    VkPhysicalDevice phys = gpus[gpu_idx];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);

    uint32_t qcnt = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, nullptr);
    std::vector<VkQueueFamilyProperties> qps(qcnt); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, qps.data());
    uint32_t qfam = 0; for (uint32_t i = 0; i < qcnt; ++i) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) { fprintf(stderr, "[GPU Selftest] vkCreateDevice failed!\n"); return 1; }
    VkQueue queue = VK_NULL_HANDLE; vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    auto find_hv = [&](uint32_t tb) -> uint32_t {
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) if ((tb & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
        return 0;
    };
    struct Buf { VkBuffer b; VkDeviceMemory m; void* ptr; };
    auto mk = [&](size_t sz, const void* init_data) -> Buf {
        Buf o{};
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = std::max<size_t>(sz, 64); bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(dev, &bci, nullptr, &o.b);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, o.b, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = find_hv(mr.memoryTypeBits);
        vkAllocateMemory(dev, &mai, nullptr, &o.m); vkBindBufferMemory(dev, o.b, o.m, 0);
        vkMapMemory(dev, o.m, 0, bci.size, 0, &o.ptr);
        if (init_data && sz > 0) memcpy(o.ptr, init_data, sz);
        return o;
    };
    auto fre = [&](Buf& o) { vkUnmapMemory(dev, o.m); vkDestroyBuffer(dev, o.b, nullptr); vkFreeMemory(dev, o.m, nullptr); };

    VkDescriptorSetLayoutBinding bs[6]{};
    for (uint32_t i = 0; i < 6; ++i) { bs[i].binding = i; bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bs[i].descriptorCount = 1; bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dslci.bindingCount = 6; dslci.pBindings = bs;
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; vkCreatePipelineLayout(dev, &plci, nullptr, &pl);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smci.codeSize = gemv_code.size() * 4; smci.pCode = gemv_code.data();
    VkShaderModule sm; vkCreateShaderModule(dev, &smci, nullptr, &sm);
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main"; cpci.layout = pl;
    VkPipeline pipe; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
    vkDestroyShaderModule(dev, sm, nullptr);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pci.queueFamilyIndex = qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool; vkCreateCommandPool(dev, &pci, nullptr, &pool);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd; vkAllocateCommandBuffers(dev, &cbai, &cmd);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(dev, &fci, nullptr, &fence);
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 24};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpci.maxSets = 4; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool; vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);

    const uint32_t M = 64, K = 128;
    std::vector<float> W(M * K), x(K), y_ref(M);
    for (uint32_t i = 0; i < M * K; ++i) W[i] = sinf((float)i * 0.137f) * 0.5f + cosf((float)i * 0.041f) * 0.3f;
    for (uint32_t r = 0; r < M; ++r) W[r * K + (r * 7u) % K] *= 8.0f;
    for (uint32_t i = 0; i < K; ++i) x[i] = cosf((float)i * 0.073f);
    for (uint32_t r = 0; r < M; ++r) { float a = 0.0f; for (uint32_t j = 0; j < K; ++j) a += W[r * K + j] * x[j]; y_ref[r] = a; }

    std::vector<float> x_rot = x;
    for (uint32_t off = 0; off < K; off += 64u) dipolar::fwht64_forward(x_rot.data() + off, dipolar::FWHT64_SIGN_MASK);

    Buf b_dummy = mk(64, nullptr), b_x = mk(K * 4, x_rot.data()), b_y = mk(M * 4, nullptr);
    int exit_code = 0;
    for (uint32_t bits : {4u, 3u, 2u}) {
        auto pm = dipolar::pack_dense_e8(W.data(), M, K, bits, true);
        Buf b_data = mk(pm.data.size() * 4, pm.data.data());
        Buf b_meta = mk(pm.meta.size() * 4, pm.meta.data());
        Buf b_cos  = mk(pm.coset.size() * 4, pm.coset.data());
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &dsai, &ds);
        VkDescriptorBufferInfo dbis[6] = {{b_dummy.b,0,VK_WHOLE_SIZE},{b_data.b,0,VK_WHOLE_SIZE},{b_meta.b,0,VK_WHOLE_SIZE},{b_cos.b,0,VK_WHOLE_SIZE},{b_x.b,0,VK_WHOLE_SIZE},{b_y.b,0,VK_WHOLE_SIZE}};
        VkWriteDescriptorSet ws[6]{};
        for (uint32_t i = 0; i < 6; ++i) { ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[i].dstSet = ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &dbis[i]; }
        vkUpdateDescriptorSets(dev, 6, ws, 0, nullptr);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        uint32_t pc[4] = {M, K, 2u, bits};
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cmd, (M + 15u) / 16u, 1, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkResetFences(dev, 1, &fence); vkQueueSubmit(queue, 1, &si, fence); vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);

        const float* y_gpu = (const float*)b_y.ptr;
        auto Wq = unpack_e8_ref(pm, true);
        double dot = 0.0, nr = 0.0, ng = 0.0; float max_cpu_gpu_diff = 0.0f; int nf = 0;
        for (uint32_t r = 0; r < M; ++r) {
            float y_cpu = 0.0f; for (uint32_t j = 0; j < K; ++j) y_cpu += Wq[r * K + j] * x[j];
            if (!std::isfinite(y_gpu[r])) nf++;
            max_cpu_gpu_diff = std::max(max_cpu_gpu_diff, fabsf(y_gpu[r] - y_cpu));
            dot += (double)y_ref[r] * y_gpu[r]; nr += (double)y_ref[r] * y_ref[r]; ng += (double)y_gpu[r] * y_gpu[r];
        }
        double cos_sim = dot / (sqrt(nr * ng) + 1e-12);
        double min_cos = (bits == 4u) ? 0.990 : ((bits == 3u) ? 0.940 : 0.800);
        printf("[GPU Selftest] %s | %u-bit E8+FWHT64 | CosSim=%.5f (min %.3f) | Max|GPU-CPU|=%.2e | NaN=%d\n",
               props.deviceName, bits, cos_sim, min_cos, max_cpu_gpu_diff, nf);
        if (nf != 0 || cos_sim < min_cos || max_cpu_gpu_diff > 1e-4f) exit_code = 1;
        fre(b_data); fre(b_meta); fre(b_cos);
    }
    fre(b_dummy); fre(b_x); fre(b_y);
    vkDestroyDescriptorPool(dev, dpool, nullptr); vkDestroyFence(dev, fence, nullptr); vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr); vkDestroyPipelineLayout(dev, pl, nullptr); vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyDevice(dev, nullptr); vkDestroyInstance(inst, nullptr);
    if (exit_code == 0) printf("[GPU Selftest] PASS: Live Vulkan SPIR-V GPU output matches CPU reference within 1e-4 across 4/3/2-bit!\n");
    return exit_code;
}

int main(int argc, char** argv) {
    std::string gguf, gemv_spv = "shaders/dipolar_e8_dense_gemv.spv", ops_spv = "shaders/dipolar_e8_transformer_ops.spv";
    std::string prompt = "Explain in two clear sentences how Vulkan compute lets integrated GPUs run local LLMs.";
    int gpu = 0, bits = 4, fwht = 64, max_toks = 128, ctx_len = 4096;
    float temp = 0.0f, top_p = 0.95f, repeat_penalty = 1.0f;
    bool selftest = false, gpu_selftest = false, interactive = false, serve_stdio = false, use_cache = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--selftest") selftest = true;
        else if (a == "--gpu-selftest") gpu_selftest = true;
        else if (a == "--interactive" || a == "-i") interactive = true;
        else if (a == "--serve-stdio") serve_stdio = true;
        else if (a == "--no-cache") use_cache = false;
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--gemv-spv" && i + 1 < argc) gemv_spv = argv[++i];
        else if (a == "--ops-spv" && i + 1 < argc) ops_spv = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu = atoi(argv[++i]);
        else if (a == "--bits" && i + 1 < argc) bits = atoi(argv[++i]);
        else if (a == "--fwht" && i + 1 < argc) fwht = atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_toks = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx_len = atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (a == "--repeat-penalty" && i + 1 < argc) repeat_penalty = (float)atof(argv[++i]);
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    }
    if (selftest) return run_cpu_selftest();
    if (gpu_selftest) return run_gpu_selftest(gpu, gemv_spv);
    if (fwht != 0 && fwht != 64) {
        fprintf(stderr, "ERROR: GPU-resident engine supports --fwht 64 or --fwht 0 (got --fwht %d).\n", fwht);
        return 1;
    }
    dipolar::GpuResidentEngine eng;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!eng.init(gpu, read_spv(gemv_spv), read_spv(ops_spv), gguf, (uint32_t)bits, (uint32_t)fwht, (uint32_t)ctx_len, use_cache)) {
        fprintf(stderr, "Init failed!\n"); return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();

    if (serve_stdio) {
        printf("READY %u %.2f %s\n", eng.max_seq, (double)eng.total_vram_bytes / (1024.0 * 1024.0), eng.gpu_name.c_str());
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line == "QUIT") break;
            if (line.rfind("REQ ", 0) != 0) continue;
            std::istringstream iss(line.substr(4));
            int rst = 1, mtok = 256;
            float r_temp = 0.0f, r_topp = 0.95f, r_rep = 1.0f;
            std::string hex_prompt;
            iss >> rst >> mtok >> r_temp >> r_topp >> r_rep >> hex_prompt;
            std::string raw_prompt = from_hex(hex_prompt);
            double pp_tps = 0, tg_tps = 0; int pt = 0, gn = 0; uint32_t nc = 0;
            eng.generate_raw(raw_prompt, mtok, [](const std::string& piece) {
                if (!piece.empty()) { printf("TOK %s\n", to_hex(piece).c_str()); fflush(stdout); }
            }, pp_tps, tg_tps, pt, gn, nc, rst != 0, r_temp, r_topp, r_rep);
            printf("END %d %d %.2f %.2f %u %u %u\n", pt, gn, pp_tps, tg_tps, eng.cur_pos, eng.max_seq, nc);
            fflush(stdout);
        }
        eng.destroy();
        return 0;
    }

    printf("[Scenario B — 1-Submit/Token GPU-Resident] GPU [%d]: %s | %d-bit E8 + FWHT-%d | VRAM: %.2f MiB (FP16 KV, FP16 host embd, 0 B LUT) | Ctx: %d | %s in %.2fs\n",
           gpu, eng.gpu_name.c_str(), bits, fwht, (double)eng.total_vram_bytes / (1024.0 * 1024.0), ctx_len,
           eng.loaded_from_cache ? "Fast-loaded (.e8bin)" : "Packed+cached (.e8bin)", load_s);

    auto run_turn = [&](const std::string& msg) {
        printf("[Response] "); fflush(stdout);
        double pp_tps = 0, tg_tps = 0; int gen_n = 0; uint32_t nan_c = 0;
        eng.generate(msg, max_toks, [](const std::string& piece) {
            printf("%s", piece.c_str()); fflush(stdout);
        }, pp_tps, tg_tps, gen_n, nan_c, true, temp, top_p, repeat_penalty);
        printf("\n[Stats] GPU: %s | 1-Submit/Tok | Prefill: %.1f tok/s | Decode: %d tok @ %.2f tok/s | Ctx: %u/%u | Non-Finite: %u\n",
               eng.gpu_name.c_str(), pp_tps, gen_n, tg_tps, eng.cur_pos, eng.max_seq, nan_c);
    };

    if (interactive) {
        printf("\n=== Interactive Multi-Turn GPU KV-Cache Chat (type /reset to clear context, /exit to quit) ===\n");
        std::string line;
        while (true) {
            printf("\n[You] "); fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "/exit" || line == "/quit" || line == "exit" || line == "quit") break;
            if (line == "/reset" || line == "/clear") {
                eng.reset_context();
                printf("[Context cleared: KV-cache position reset to 0/%u]\n", eng.max_seq);
                continue;
            }
            if (line.empty()) continue;
            run_turn(line);
        }
    } else {
        printf("[Prompt] %s\n", prompt.c_str());
        run_turn(prompt);
    }
    eng.destroy();
    return 0;
}
