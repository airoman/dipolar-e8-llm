package com.dipolar.e8llm;

import android.app.Activity;
import android.content.Intent;
import android.content.res.AssetManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    static {
        System.loadLibrary("dipolar_e8_android");
    }

    private static final int REQ_PICK_GGUF = 1001;

    private native String nativeInitModel(AssetManager assets, String ggufPath, int bits, int fwht);
    private native String nativeGenerate(String prompt, int maxTokens);
    private native void nativeResetContext();

    private TextView tvStatus;
    private TextView tvChat;
    private ScrollView svChat;
    private EditText etPrompt;
    private Button btnSend;
    private Button btnPick;
    private Button btnBits;
    private int currentBits = 4;
    private String loadedGgufPath = null;
    private boolean modelReady = false;
    private final ExecutorService bg = Executors.newSingleThreadExecutor();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0B1020"));
        root.setPadding(28, 48, 28, 28);

        TextView tvTitle = new TextView(this);
        tvTitle.setText("Dipolar E8 LLM (Vulkan 1.1+ · 0 B LUT)");
        tvTitle.setTextColor(Color.parseColor("#E2E8F0"));
        tvTitle.setTextSize(18f);
        tvTitle.setTypeface(Typeface.DEFAULT_BOLD);
        root.addView(tvTitle);

        tvStatus = new TextView(this);
        tvStatus.setText("Load a Q8_0 GGUF model (or adb push to app files/model.gguf)");
        tvStatus.setTextColor(Color.parseColor("#38BDF8"));
        tvStatus.setTextSize(12f);
        tvStatus.setPadding(0, 8, 0, 14);
        root.addView(tvStatus);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        btnPick = makeBtn("Load GGUF", "#2563EB");
        btnBits = makeBtn("4.625 bpw", "#7C3AED");
        Button btnReset = makeBtn("New Chat", "#475569");
        LinearLayout.LayoutParams lp1 = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lp1.setMargins(0, 0, 8, 0);
        LinearLayout.LayoutParams lp2 = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lp2.setMargins(0, 0, 8, 0);
        bar.addView(btnPick, lp1);
        bar.addView(btnBits, lp2);
        bar.addView(btnReset, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.9f));
        root.addView(bar);

        btnReset.setOnClickListener(v -> {
            bg.execute(() -> {
                nativeResetContext();
                runOnUiThread(() -> {
                    tvChat.setText("[New Chat — FP16 GPU KV-Cache cleared (0/4096)]\n");
                    tvStatus.setText("Context cleared.");
                });
            });
        });

        svChat = new ScrollView(this);
        svChat.setBackgroundColor(Color.parseColor("#111827"));
        svChat.setPadding(20, 20, 20, 20);
        tvChat = new TextView(this);
        tvChat.setTextColor(Color.parseColor("#F1F5F9"));
        tvChat.setTextSize(14f);
        tvChat.setText("Welcome to Dipolar E8 LLM (Scenario B: 1-Submit/Token GPU-Resident Vulkan 1.1+).\n"
                + "• 0 Bytes LUT · FWHT-64 · FP16 KV (4096) · 0 NaN · 39 Lean 4 Proofs\n"
                + "• Tap 'Load GGUF' or adb push qwen2.5-0.5b-instruct-q8_0.gguf to:\n"
                + "  " + getExternalFilesDir(null) + "/model.gguf\n\n");
        svChat.addView(tvChat);
        LinearLayout.LayoutParams lpChat = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f);
        lpChat.setMargins(0, 16, 0, 16);
        root.addView(svChat, lpChat);

        LinearLayout inputRow = new LinearLayout(this);
        inputRow.setOrientation(LinearLayout.HORIZONTAL);
        inputRow.setGravity(Gravity.CENTER_VERTICAL);
        etPrompt = new EditText(this);
        etPrompt.setHint("Ask local GPU LLM...");
        etPrompt.setText("Explain in two clear sentences how Vulkan compute lets Android phones run local LLMs.");
        etPrompt.setTextColor(Color.WHITE);
        etPrompt.setHintTextColor(Color.parseColor("#64748B"));
        etPrompt.setBackgroundColor(Color.parseColor("#1E293B"));
        etPrompt.setPadding(20, 16, 20, 16);
        btnSend = makeBtn("Send", "#16A34A");
        LinearLayout.LayoutParams lpEt = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lpEt.setMargins(0, 0, 12, 0);
        inputRow.addView(etPrompt, lpEt);
        inputRow.addView(btnSend, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        root.addView(inputRow);

        setContentView(root);

        btnPick.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            startActivityForResult(intent, REQ_PICK_GGUF);
        });

        btnBits.setOnClickListener(v -> {
            currentBits = (currentBits == 4) ? 3 : 4;
            btnBits.setText(currentBits == 4 ? "4.625 bpw" : "3.625 bpw");
            if (loadedGgufPath != null) loadModelAsync(loadedGgufPath);
        });

        btnSend.setOnClickListener(v -> {
            if (!modelReady) {
                tvStatus.setText("Please load a Q8_0 GGUF model first.");
                return;
            }
            String prompt = etPrompt.getText().toString().trim();
            if (prompt.isEmpty()) return;
            etPrompt.setText("");
            btnSend.setEnabled(false);
            appendChat("\n[You] " + prompt + "\n[E8 GPU] ");
            bg.execute(() -> {
                String stats = nativeGenerate(prompt, 128);
                runOnUiThread(() -> {
                    appendChat("\n[" + stats + "]\n");
                    tvStatus.setText(stats);
                    btnSend.setEnabled(true);
                });
            });
        });

        // Auto-load if model.gguf was pushed via adb to external app files directory
        File autoModel = new File(getExternalFilesDir(null), "model.gguf");
        if (autoModel.exists() && autoModel.length() > 10_000_000L) {
            loadedGgufPath = autoModel.getAbsolutePath();
            loadModelAsync(loadedGgufPath);
        }
    }

    private Button makeBtn(String text, String hexBg) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(Color.WHITE);
        b.setBackgroundColor(Color.parseColor(hexBg));
        b.setTextSize(12f);
        b.setPadding(20, 12, 20, 12);
        return b;
    }

    private void appendChat(String s) {
        tvChat.append(s);
        svChat.post(() -> svChat.fullScroll(ScrollView.FOCUS_DOWN));
    }

    // Called from C++ JNI for every streamed token
    public void onNativeToken(final String piece) {
        runOnUiThread(() -> appendChat(piece));
    }

    private void loadModelAsync(String path) {
        modelReady = false;
        btnSend.setEnabled(false);
        btnBits.setEnabled(false);
        btnPick.setEnabled(false);
        tvStatus.setText("Packing Dense E8 " + currentBits + "-bit + FWHT-64 to Vulkan VRAM...");
        bg.execute(() -> {
            String res = nativeInitModel(getAssets(), path, currentBits, 64);
            runOnUiThread(() -> {
                tvStatus.setText(res);
                modelReady = res.startsWith("READY");
                btnSend.setEnabled(modelReady);
                btnBits.setEnabled(true);
                btnPick.setEnabled(true);
                appendChat("\n[Engine] " + res + "\n");
            });
        });
    }

    @Override
    protected void onActivityResult(int req, int resCode, Intent data) {
        super.onActivityResult(req, resCode, data);
        if (req == REQ_PICK_GGUF && resCode == RESULT_OK && data != null && data.getData() != null) {
            Uri uri = data.getData();
            tvStatus.setText("Copying GGUF into app storage...");
            bg.execute(() -> {
                try {
                    File dst = new File(getExternalFilesDir(null), "model.gguf");
                    try (InputStream in = getContentResolver().openInputStream(uri);
                         FileOutputStream out = new FileOutputStream(dst)) {
                        byte[] buf = new byte[1024 * 1024];
                        int n;
                        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                    }
                    loadedGgufPath = dst.getAbsolutePath();
                    runOnUiThread(() -> loadModelAsync(loadedGgufPath));
                } catch (Exception e) {
                    runOnUiThread(() -> tvStatus.setText("Copy failed: " + e.getMessage()));
                }
            });
        }
    }
}
