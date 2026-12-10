// ============================================================================
// bench_llm_kernels_vulkan.cpp
// Hardware Vulkan 1.2+ Interleaved Compute Benchmark for Massive-Scale LLM Kernels:
//   [1] E8 LLM Weight Quantization (240-Root Codebook Scan vs O(8) Table-Free)
//   [2] Transformer RMSNorm (Guarded if+sqrt vs Branchless Dipolar RMSNorm)
//   [3] AdamW Optimizer Step (Guarded if+sqrt vs Branchless Dipolar AdamW)
//
// Injects 20% dead-neuron / zero-gradient blocks into SSBO and audits 0 NaN/Inf.
// License: Apache-2.0 | Part of the Dipolar Geometry Series
// ============================================================================

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define VK_CHECK(call)                                                        \
    do {                                                                      \
        VkResult res_ = (call);                                               \
        if (res_ != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "Vulkan error %d at line %d\n", (int)res_,   \
                         __LINE__);                                           \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

struct PushConstants {
    uint32_t count;
    uint32_t mode;
    uint32_t iters;
    float eps2;
};

struct TrialRecord {
    std::string gpu_name;
    std::string gpu_type;
    std::string workload;
    uint32_t blocks8d;
    uint32_t iters;
    uint32_t trial_idx;
    double base_ms;
    double dip_ms;
    double ratio;
};

static std::vector<uint32_t> load_spv(const char* path) {
    std::ifstream f(path, std::ios::ate | std::ios::binary);
    if (!f.is_open()) {
        std::fprintf(stderr, "Failed to open SPIR-V file: %s\n", path);
        std::exit(1);
    }
    size_t sz = static_cast<size_t>(f.tellg());
    std::vector<uint32_t> buf(sz / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static uint32_t find_mem_type(VkPhysicalDevice pdev, uint32_t type_bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) {
            return i;
        }
    }
    std::fprintf(stderr, "Failed to find requested Vulkan memory type.\n");
    std::exit(1);
}

static void create_buffer(VkDevice dev, VkPhysicalDevice pdev, VkDeviceSize size,
                          VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                          VkBuffer& buf, VkDeviceMemory& mem) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &buf));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, buf, &mr);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(pdev, mr.memoryTypeBits, props);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
    VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));
}

static void benchmark_device(VkPhysicalDevice pdev, const std::vector<uint32_t>& spv,
                             bool is_igpu_scale, std::vector<TrialRecord>& all_records,
                             std::string& json_summary, bool first_dev) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pdev, &props);
    const double ns_per_tick = static_cast<double>(props.limits.timestampPeriod);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, qfs.data());

    uint32_t compute_qf = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
            compute_qf = i;
            break;
        }
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = compute_qf;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pdev, &dci, nullptr, &dev));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, compute_qf, 0, &queue);

    // Each element is an 8D LLM block (2 x vec4 = 32 bytes)
    const uint32_t N_MAX = is_igpu_scale ? (512u * 1024u) : (2u * 1024u * 1024u);
    const uint32_t N_E8  = is_igpu_scale ? (64u * 1024u)  : (512u * 1024u);
    const uint32_t IT_E8 = is_igpu_scale ? 2u : 4u;
    const uint32_t IT_NORM = is_igpu_scale ? 12u : 32u;
    const VkDeviceSize BYTES = static_cast<VkDeviceSize>(N_MAX) * sizeof(float) * 8u;

    VkBuffer stage_in, stage_out, dev_in, dev_out;
    VkDeviceMemory mem_stage_in, mem_stage_out, mem_dev_in, mem_dev_out;

    create_buffer(dev, pdev, BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  stage_in, mem_stage_in);
    create_buffer(dev, pdev, BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  stage_out, mem_stage_out);
    create_buffer(dev, pdev, BYTES,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dev_in, mem_dev_in);
    create_buffer(dev, pdev, BYTES,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dev_out, mem_dev_out);

    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    binds[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2;
    dslci.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout playout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &playout));

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    VkShaderModule smod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &smod));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = smod;
    cpci.stage.pName = "main";
    cpci.layout = playout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorBufferInfo dbi[2] = {{dev_in, 0, BYTES}, {dev_out, 0, BYTES}};
    VkWriteDescriptorSet wds[2]{};
    for (int i = 0; i < 2; ++i) {
        wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[i].dstSet = dset;
        wds[i].dstBinding = static_cast<uint32_t>(i);
        wds[i].descriptorCount = 1;
        wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, 2, wds, 0, nullptr);

    VkCommandPoolCreateInfo cmdpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmdpci.queueFamilyIndex = compute_qf;
    cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cmdpci, nullptr, &cmdpool));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    const uint32_t TRIALS = 25u;
    const uint32_t WARMUPS = 12u;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = TRIALS * 4u;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));

    // Upload Gaussian LLM weights/activations with 20% dead-neuron (exact 0.0) blocks
    {
        float* ptr = nullptr;
        VK_CHECK(vkMapMemory(dev, mem_stage_in, 0, BYTES, 0, reinterpret_cast<void**>(&ptr)));
        std::mt19937 rng(2026);
        std::normal_distribution<float> norm(0.0f, 1.0f);
        for (uint32_t i = 0; i < N_MAX; ++i) {
            if ((i % 5u) == 0u) {
                for (int k = 0; k < 8; ++k) ptr[8 * i + k] = 0.0f;
            } else {
                for (int k = 0; k < 8; ++k) ptr[8 * i + k] = norm(rng);
            }
        }
        vkUnmapMemory(dev, mem_stage_in);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy cp{0, 0, BYTES};
        vkCmdCopyBuffer(cmd, stage_in, dev_in, 1, &cp);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    }

    struct DistStats { double med, p25, p75, iqr, min_v, max_v; };
    struct PairStats { DistStats base, dip, ratio; double min_ratio; uint32_t nan_count; };

    auto calc_dist = [](std::vector<double> v) -> DistStats {
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        return {v[n / 2u], v[n / 4u], v[(3u * n) / 4u], v[(3u * n) / 4u] - v[n / 4u], v.front(), v.back()};
    };

    auto run_pair = [&](const char* wname, uint32_t count_blocks, uint32_t iters,
                        uint32_t mode_base, uint32_t mode_dip) -> PairStats {
        PushConstants pc_base{count_blocks, mode_base, iters, 1e-10f};
        PushConstants pc_dip{count_blocks, mode_dip, iters, 1e-10f};
        uint32_t groups = (count_blocks + 255u) / 256u;

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 0, TRIALS * 4u);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, nullptr);

        for (uint32_t w = 0; w < WARMUPS; ++w) {
            const auto& pw = (w & 1u) ? pc_dip : pc_base;
            vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pw), &pw);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        for (uint32_t t = 0; t < TRIALS; ++t) {
            vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_base), &pc_base);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 4u * t + 0u);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 4u * t + 1u);

            vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_dip), &pc_dip);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 4u * t + 2u);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 4u * t + 3u);
        }
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        std::vector<uint64_t> ts(TRIALS * 4u, 0);
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, TRIALS * 4u, ts.size() * sizeof(uint64_t),
                                       ts.data(), sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

        const char* dev_type_str = is_igpu_scale ? "integrated_igpu" : "discrete_dgpu";
        std::vector<double> base_v, dip_v, rat_v;
        for (uint32_t t = 0; t < TRIALS; ++t) {
            double bms = static_cast<double>(ts[4u * t + 1u] - ts[4u * t + 0u]) * ns_per_tick * 1e-6;
            double dms = static_cast<double>(ts[4u * t + 3u] - ts[4u * t + 2u]) * ns_per_tick * 1e-6;
            double r = (dms > 0.0) ? (bms / dms) : 1.0;
            base_v.push_back(bms); dip_v.push_back(dms); rat_v.push_back(r);
            all_records.push_back({props.deviceName, dev_type_str, wname, count_blocks, iters, t, bms, dms, r});
        }

        // Readback dipolar output and verify 0 NaN / 0 Inf
        VkDeviceSize read_bytes = static_cast<VkDeviceSize>(count_blocks) * sizeof(float) * 8u;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy cp{0, 0, read_bytes};
        vkCmdCopyBuffer(cmd, dev_out, stage_out, 1, &cp);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        float* out_ptr = nullptr;
        VK_CHECK(vkMapMemory(dev, mem_stage_out, 0, read_bytes, 0, reinterpret_cast<void**>(&out_ptr)));
        uint32_t nans = 0;
        for (uint32_t i = 0; i < count_blocks * 8u; ++i) {
            if (!std::isfinite(out_ptr[i])) ++nans;
        }
        vkUnmapMemory(dev, mem_stage_out);

        DistStats bs = calc_dist(base_v), ds = calc_dist(dip_v), rs = calc_dist(rat_v);
        return {bs, ds, rs, (ds.min_v > 0.0) ? (bs.min_v / ds.min_v) : 1.0, nans};
    };

    std::printf("\n=====================================================================\n");
    std::printf("GPU: %s (%s)\n", props.deviceName, is_igpu_scale ? "Integrated iGPU" : "Discrete dGPU");
    std::printf("=====================================================================\n");

    struct Job { const char* name; uint32_t cnt; uint32_t it; uint32_t mb; uint32_t md; };
    Job jobs[3] = {
        {"E8 LLM Quantizer (240-Root Codebook vs O(8) Table-Free)", N_E8, IT_E8, 0u, 1u},
        {"Transformer RMSNorm (Guarded if+sqrt vs Branchless Dipolar)", N_MAX, IT_NORM, 2u, 3u},
        {"AdamW Optimizer Step (Guarded if+sqrt vs Branchless Dipolar)", N_MAX, IT_NORM, 4u, 5u}
    };

    if (!first_dev) json_summary += ",\n";
    json_summary += "    {\n      \"gpu_name\": \"" + std::string(props.deviceName) + "\",\n";
    json_summary += "      \"gpu_type\": \"" + std::string(is_igpu_scale ? "integrated_igpu" : "discrete_dgpu") + "\",\n";
    json_summary += "      \"workloads\": [\n";

    for (int j = 0; j < 3; ++j) {
        PairStats ps = run_pair(jobs[j].name, jobs[j].cnt, jobs[j].it, jobs[j].mb, jobs[j].md);
        double gparams_s = ((double)jobs[j].cnt * 8.0 * (double)jobs[j].it) / (ps.dip.med * 1e6);
        std::printf("  [%d] %s (%u 8D-blocks x %u iters)\n", j + 1, jobs[j].name, jobs[j].cnt, jobs[j].it);
        std::printf("      Baseline : med=%7.3f ms  [P25=%7.3f, P75=%7.3f, min=%7.3f]\n",
                    ps.base.med, ps.base.p25, ps.base.p75, ps.base.min_v);
        std::printf("      Dipolar  : med=%7.3f ms  [P25=%7.3f, P75=%7.3f, min=%7.3f]  (%.2f G scalars/s)\n",
                    ps.dip.med, ps.dip.p25, ps.dip.p75, ps.dip.min_v, gparams_s);
        std::printf("      Speedup  : med=%.3fx  (MinRatio=%.3fx)  |  NonFinite=%u\n",
                    ps.ratio.med, ps.min_ratio, ps.nan_count);

        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "        {\"name\": \"%s\", \"blocks8d\": %u, \"iters\": %u, \"base_med_ms\": %.4f, "
            "\"dip_med_ms\": %.4f, \"ratio_med\": %.4f, \"min_ratio\": %.4f, \"throughput_gscalars_s\": %.3f, \"nan_count\": %u}%s\n",
            jobs[j].name, jobs[j].cnt, jobs[j].it, ps.base.med, ps.dip.med, ps.ratio.med,
            ps.min_ratio, gparams_s, ps.nan_count, (j < 2) ? "," : "");
        json_summary += buf;
    }
    json_summary += "      ]\n    }";

    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cmdpool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipeline, nullptr);
    vkDestroyShaderModule(dev, smod, nullptr);
    vkDestroyPipelineLayout(dev, playout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyBuffer(dev, stage_in, nullptr); vkFreeMemory(dev, mem_stage_in, nullptr);
    vkDestroyBuffer(dev, stage_out, nullptr); vkFreeMemory(dev, mem_stage_out, nullptr);
    vkDestroyBuffer(dev, dev_in, nullptr); vkFreeMemory(dev, mem_dev_in, nullptr);
    vkDestroyBuffer(dev, dev_out, nullptr); vkFreeMemory(dev, mem_dev_out, nullptr);
    vkDestroyDevice(dev, nullptr);
}

int main(int argc, char** argv) {
    std::string spv_path = "shaders/dipolar_llm_kernels.spv";
    std::string csv_path, json_path;
    bool all_devices = true;
    int req_dev = -1;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--spv") == 0 && i + 1 < argc) spv_path = argv[++i];
        else if (std::strcmp(argv[i], "--export-csv") == 0 && i + 1 < argc) csv_path = argv[++i];
        else if (std::strcmp(argv[i], "--export-json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) { req_dev = std::atoi(argv[++i]); all_devices = false; }
        else if (std::strcmp(argv[i], "--all-devices") == 0) all_devices = true;
    }

    auto spv = load_spv(spv_path.c_str());

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "DipolarGPULLMKernelsBench";
    ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t dev_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &dev_count, nullptr));
    std::vector<VkPhysicalDevice> devs(dev_count);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &dev_count, devs.data()));

    std::vector<TrialRecord> records;
    std::string json_body;
    bool first = true;
    for (uint32_t i = 0; i < dev_count; ++i) {
        if (!all_devices && static_cast<int>(i) != req_dev) continue;
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devs[i], &p);
        benchmark_device(devs[i], spv, (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU),
                         records, json_body, first);
        first = false;
    }

    if (!csv_path.empty()) {
        std::ofstream cf(csv_path);
        cf << "gpu_name,gpu_type,workload,blocks8d,iters,trial_idx,base_ms,dip_ms,ratio\n";
        for (const auto& r : records) {
            cf << "\"" << r.gpu_name << "\"," << r.gpu_type << ",\"" << r.workload << "\","
               << r.blocks8d << "," << r.iters << "," << r.trial_idx << ","
               << r.base_ms << "," << r.dip_ms << "," << r.ratio << "\n";
        }
        std::printf("\nExported %zu raw trial rows to %s\n", records.size(), csv_path.c_str());
    }

    if (!json_path.empty()) {
        std::ofstream jf(json_path);
        jf << "{\n  \"benchmark\": \"dipolar-gpu-llm-kernels\",\n  \"devices\": [\n"
           << json_body << "\n  ]\n}\n";
        std::printf("Exported summary JSON to %s\n", json_path.c_str());
    }

    vkDestroyInstance(inst, nullptr);
    return 0;
}
