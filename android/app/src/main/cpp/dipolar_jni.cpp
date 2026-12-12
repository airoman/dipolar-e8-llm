#include <jni.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>
#include "dipolar_e8_gpu_resident.hpp"
#include <memory>
#include <mutex>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "DipolarE8", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "DipolarE8", __VA_ARGS__)

static std::mutex g_mtx;
static std::unique_ptr<dipolar::GpuResidentEngine> g_engine;

static std::vector<uint32_t> load_asset_spv(AAssetManager* mgr, const char* name) {
    AAsset* a = AAssetManager_open(mgr, name, AASSET_MODE_BUFFER);
    if (!a) { LOGE("Cannot open asset %s", name); return {}; }
    off_t sz = AAsset_getLength(a);
    std::vector<uint32_t> out((size_t)(sz / 4));
    AAsset_read(a, out.data(), (size_t)sz);
    AAsset_close(a);
    return out;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_dipolar_e8llm_MainActivity_nativeInitModel(
    JNIEnv* env, jobject /*thiz*/, jobject assetManager, jstring jGgufPath, jint bits, jint fwht)
{
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_engine) { g_engine->destroy(); g_engine.reset(); }

    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    auto gemv_spv = load_asset_spv(mgr, "dipolar_e8_dense_gemv.spv");
    auto ops_spv  = load_asset_spv(mgr, "dipolar_e8_transformer_ops.spv");
    if (gemv_spv.empty() || ops_spv.empty()) {
        return env->NewStringUTF("ERROR: Failed to load SPIR-V shaders from APK assets.");
    }

    const char* cpath = env->GetStringUTFChars(jGgufPath, nullptr);
    std::string path(cpath);
    env->ReleaseStringUTFChars(jGgufPath, cpath);

    auto eng = std::make_unique<dipolar::GpuResidentEngine>();
    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = eng->init(0, gemv_spv, ops_spv, path, (uint32_t)bits, (uint32_t)fwht, 2048);
    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    if (!ok) {
        return env->NewStringUTF("ERROR: Vulkan 1.1+ init or GGUF load failed (use a Q8_0 or F32 GGUF).");
    }

    char info[512];
    snprintf(info, sizeof(info),
             "READY | GPU: %s | Dense E8 %d-bit (FWHT-%d, 0 B LUT) | %.1f MB VRAM | Loaded in %.2fs",
             eng->gpu_name.c_str(), (int)bits, (int)fwht,
             (double)eng->total_vram_bytes / (1024.0 * 1024.0), load_s);
    LOGI("%s", info);
    g_engine = std::move(eng);
    return env->NewStringUTF(info);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_dipolar_e8llm_MainActivity_nativeGenerate(
    JNIEnv* env, jobject thiz, jstring jPrompt, jint maxTokens)
{
    std::lock_guard<std::mutex> lk(g_mtx);
    if (!g_engine) return env->NewStringUTF("ERROR: Load a GGUF model first.");

    const char* cp = env->GetStringUTFChars(jPrompt, nullptr);
    std::string prompt(cp);
    env->ReleaseStringUTFChars(jPrompt, cp);

    jclass cls = env->GetObjectClass(thiz);
    jmethodID cb = env->GetMethodID(cls, "onNativeToken", "(Ljava/lang/String;)V");

    double pp_tps = 0.0, tg_tps = 0.0;
    int gen_n = 0;
    uint32_t nan_c = 0;
    g_engine->generate(prompt, (int)maxTokens, [&](const std::string& piece) {
        if (cb && !piece.empty()) {
            jstring jp = env->NewStringUTF(piece.c_str());
            env->CallVoidMethod(thiz, cb, jp);
            env->DeleteLocalRef(jp);
        }
    }, pp_tps, tg_tps, gen_n, nan_c);

    char stats[256];
    snprintf(stats, sizeof(stats),
             "1-Submit/Tok | Prefill: %.1f tok/s | Decode: %d tok @ %.2f tok/s | Ctx: %u/%u | NaN: %u",
             pp_tps, gen_n, tg_tps, g_engine->cur_pos, g_engine->max_seq, nan_c);
    LOGI("%s", stats);
    return env->NewStringUTF(stats);
}

extern "C" JNIEXPORT void JNICALL
Java_com_dipolar_e8llm_MainActivity_nativeResetContext(JNIEnv* /*env*/, jobject /*thiz*/) {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_engine) g_engine->reset_context();
}
