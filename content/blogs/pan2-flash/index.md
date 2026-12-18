+++
title = "PAN2-Flash: Generating five seconds of video in 1.43 seconds"
description = "PAN2-Flash renders a five-second clip from a prepared plan in four denoising calls on four GB200 GPUs. We also test a smaller decoder, a shared text encoder and a planner trained on physical reasoning."
date = 2026-12-18T00:00:00-08:00
authors = ["Aryan Kumar", "Will Lin", "Hao Zhang"]
author = "Aryan Kumar, Will Lin, Hao Zhang"
authorOnNewLine = true
ShowReadingTime = true
ShowToc = false
draft = true
contentClass = "post-content-justified pan2-article"
# Hide from site listings while in review. The GitHub draft is public.
[build]
    list = "never"
url = "/blogs/pan2-flash/"
[cover]
    image = "img/cover.jpg"
    alt = "PAN2-Flash 4-step NVFP4 world simulation at 704x1248"
    caption = "Four denoising calls with the 11.66 GB PAN2-Flash NVFP4 diffusion transformer. The five-second benchmark starts from a prepared plan and runs on four GB200 GPUs at 704×1248 and 24 fps."
    relative = true
    hiddenInSingle = false
[socialIcons]
    [[socialIcons.icon]]
      name = "twitter"
      url = "https://twitter.com/haoailab"
    [[socialIcons.icon]]
      name = "github"
      url = "https://github.com/hao-ai-lab/FastVideo"
+++

<div class="p2-byline">
  <span class="p2-by-team">FastVideo</span>
  <span class="p2-by-item"><a href="https://github.com/aryan5v">Aryan Kumar</a> <a href="https://x.com/aryan_xv" aria-label="Aryan X"><i class="fab fa-x-twitter"></i></a> <a href="https://www.linkedin.com/in/aryan-kumar01" aria-label="Aryan LinkedIn"><i class="fab fa-linkedin"></i></a></span>
  <span class="p2-by-sep">·</span>
  <span class="p2-by-item"><a href="https://github.com/SolitaryThinker">Will Lin</a> <a href="https://x.com/wlsaidhi" aria-label="Will X"><i class="fab fa-x-twitter"></i></a></span>
  <span class="p2-by-sep">·</span>
  <span class="p2-by-item"><a href="https://github.com/zhisbug">Hao Zhang</a> <a href="https://x.com/haozhangml" aria-label="Hao X"><i class="fab fa-x-twitter"></i></a></span>
</div>

{{< socialBadges github="hao-ai-lab/FastVideo" huggingface="https://huggingface.co/FastVideo" slack="https://join.slack.com/t/fastvideo/shared_invite/zt-3f4lao1uq-u~Ipx6Lt4J27AlD2y~IdLQ" >}}

<nav class="p2-index" aria-label="Contents">
  <a href="#the-stack">The stack</a>
  <a href="#fastvae-1">FastVAE-1 &amp; Live</a>
  <a href="#encoder-bridge">Encoder bridge</a>
  <a href="#wren-1">Wren-1</a>
  <a href="#four-step-dit">Teacher SFT &amp; 4-step DiT</a>
  <a href="#benchmarks">Benchmarks</a>
  <a href="#cookbook">Cookbook</a>
  <a href="#gallery">Gallery</a>
</nav>

How long does it take to see what happens after a ball hits the sand? Given a scene plan, [PAN 2](https://ifm.ai/pan/) takes **56.25 seconds** to render a five-second clip on four GB200 GPUs. [FastPAN2](/blogs/fastpan2/) brings that down to **2.95 seconds**. **PAN2-Flash takes 1.43 seconds** on the same hardware.

We cut the number of calls to the diffusion transformer (DiT) from 100 to four. That made two other costs hard to ignore. The video decoder took nearly a second on one GPU, and a separate language model occupied almost 16 GB just to encode a plan the first model had already written.

<div class="p2-ledger">
  <div class="p2-led-cell pop"><span class="p2-led-num">1.43 s</span><span class="p2-led-txt">to render 5 s of video from a prepared plan on 4× GB200</span></div>
  <div class="p2-led-cell"><span class="p2-led-num">11.66 GB</span><span class="p2-led-txt">packed NVFP4 DiT, down from 67.4 GB</span></div>
  <div class="p2-led-cell"><span class="p2-led-num">42.57</span><span class="p2-led-txt">Physics-IQ Verified with fixed plans across 198 clips</span></div>
  <div class="p2-led-cell"><span class="p2-led-num">14.4×</span><span class="p2-led-txt">faster decoding with FastVAE-1 on one GB200 (54 ms vs. 779 ms)</span></div>
</div>

Watch the ball leave the gripper. When does the sand deform, and how long does it take to settle? Both comparisons use the same starting frames for all three models.

{{< pan2-threeway-carousel id="pan2-main-tri" >}}

---

## The stack at a glance {#the-stack}

**The speed benchmark changes the renderer.** We keep the Qwen3.5 text encoder and Wan2.2 decoder and swap in the four-step DiT. The 1.43-second measurement includes text encoding, denoising, decoding and transfer to the host. The planner has already written the scene.

**The compact configuration also changes the planner, encoder and decoder.** Wren-1 writes the plan, the bridge reuses its backbone to encode it, and FastVAE-1 turns the result into pixels. We estimate **33.6 GB of unique weights** for image-to-video generation, down **68.4%** from 106.3 GB for PAN 2 with Inkling Mini. That estimate includes Wan’s image encoder and an INT8 prompt refiner. The current dependencies occupy about 52.4 GB while we validate the standalone package.

{{< pan2-fig name="fig_iso_stack_architecture" title="Figure 1. The standard and compact configurations. The totals include the planner, prompt refiner and video encoder. The compact total is a packaging estimate." >}}

We started with the decoder because we could measure its effect directly by giving two decoders the same video latent.

---

## 1. Why a larger decoder ran 13× faster {#fastvae-1}

On one GB200, Wan2.2 takes **779 ms** to decode 121 frames at 704×1248 and uses about 17 GB of peak activation memory.

We trained two decoders for 4,000 steps each. The 14.3M-parameter model spent much of its time moving high-resolution feature maps through memory. It took **740 ms** to decode a clip. A 43.1M-parameter model that kept most computation at low resolution took **58 ms**. Tripling the parameter count made room for a design that ran nearly 13× faster.

Our decoder, **FastVAE-1**, keeps seven causal residual blocks at the latent resolution of `31×44×78` and upsamples near the end. That works well for flat regions, but fine details like fingers and lettering can soften. To recover detail, we run a selective refinement loop at `61×88×156`.

1. Every tile passes through the same attention block once.
2. A small router predicts how much a second pass would improve each tile. It sends the top **25%** (858 of 3,432) through that block again, reusing the weights.
3. During training, we supervise the router with the measured gain from a second pass. A blurry tile gets priority only if another pass can sharpen it.

FastVAE-1 reads the same 48-channel latents as Wan2.2. It can replace the decoder in **PAN 2, FastPAN2 or PAN2-Flash** without retraining the DiT. Image and video inputs still use Wan’s encoder.

{{< pan2-fig name="fig_iso_fastvae_router" title="Figure 2. A shared block refines the quarter of tiles with the largest predicted improvement." >}}

The BF16 decoder weighs **86 MB**, about 92% less than Wan’s 1.11 GB decoder. We trained the Quality variant with a temporal residual loss and masked crop boundaries. On 48 real videos, median LPIPS fell from 0.0961 to 0.0438 at the same measured latency. Wan still recovers more fine texture, so it remains the default final decoder.

{{< table title="Table 1. Complete decoder comparison across 48 full-resolution (704×1248) real videos (median). FastVAE-1 drops directly onto PAN 2, FastPAN2, and PAN2-Flash latents." >}}
| Decoder | BF16 Decoder Size | 1× GB200 Decode | PSNR (↑) | LPIPS (↓) | Temporal Err (↓) |
|---|---:|---:|---:|---:|---:|
| *Stock Wan2.2 Decoder* | ~1.11 GB *(2.82 GB FP32 enc+dec)* | 779 ms | 37.71 dB | 0.0161 | 0.0174 |
| **FastVAE-1 Fast** | 86 MB (43.1M) | **54 ms (14.4×)** | 33.40 dB | 0.0961 | 0.0186 |
| **FastVAE-1 Quality** | **86 MB (43.1M)** | **54 ms (14.4×)** | **36.08 dB** | **0.0438 (−54% vs Fast)** | **0.0182** |
{{</ table >}}

### Comparing decoders on the same latent

Both players decode **the same final latent**. We matched the crop, color conversion and H.264 compression (CRF 18). Pause on a moving hand and use **2× Zoom** to compare the fingers and the weave of the basket.

{{< pan2-sync-compare id="pan2-dec-cmp" mode="decoder" >}}

### Live stage previews during denoising

**FastVAE-1 Live** decodes a 312×176 preview from an intermediate estimate of the clean latent while the DiT keeps working. Sessions share one CUDA stream per GPU. We saw no allocator flushes across 148 clips and no changes to the final output in 74 paired checks.

In a separate **single-GPU** test, the first preview showed the layout at **0.90 s** and motion at **1.20 s**. The final clip arrived at **3.25 s** with previews enabled and **3.12 s** with them disabled. The extra 130 ms bought us a look at the motion almost two seconds earlier.

{{< pan2-live-timeline >}}

---

## 2. One language model can plan and encode {#encoder-bridge}

Suppose the user asks for a yellow toy bus to roll **behind** a flowerpot. The planner writes the scene. A separate 15.87 GB Qwen3.5 encoder reads it and produces the vectors that steer the DiT. Can we reuse the planner’s weights and still preserve the difference between *behind* and *in front of*?

Our bridge uses the same backbone twice. Wren, our fine-tuned version of Inkling Mini, writes the plan with its planning adapter enabled. Then we disable the adapter, clear the key-value cache and read the finished plan with the frozen backbone. We collect the hidden states at the end of each of three recurrent passes plus the final state.

**Align the tokens.** Qwen reads `" rolls"` as one token. Inkling reads `" roll"` and `"s"`. Matching tokens by index would put the “s” where Qwen expects “behind.” We keep Qwen’s tokenizer and find the first and last Inkling tokens that overlap each Qwen character span. The bridge combines their features and emits one 4,096-dimensional vector per Qwen position.

**Preserve the edit.** In our first prototype, swapping in the wrong caption barely changed the loss. So we trained an eight-layer, 261M-parameter bridge on **6,126 pairs** of captions that differ in one detail. We match Qwen’s features before and after PAN 2’s frozen prompt refiner. We also match how much the refined features change when the bus moves from behind the pot to the front.

{{< pan2-fig name="fig_iso_bridge_dualpass" title="Figure 3. Two passes through one backbone. The bridge maps the second pass to the input format the frozen DiT expects." >}}

The bridge saves **15.35 GB** of encoder weights. On 150 held-out prompt pairs, the two encoders scored within 0.001 on edit contrast, a measure of how well the conditioning distinguishes the two captions. On a separate 40-pair test with an earlier NVFP4 renderer, the bridge trailed Qwen (0.1808 vs. 0.2378). The tests used different prompts and configurations, so we cannot attribute that gap to quantization alone. Qwen also encodes faster and remains the default.

{{< table title="Table 2. The bridge and Qwen on 150 held-out prompt pairs. Latency is measured on one GB200." >}}
| Metric | Inkling + 261M Bridge | Stock Qwen3.5 9B | Difference |
|---|---:|---:|---|
| Encoder weights | **0.52 GB** | 15.87 GB | −15.35 GB |
| Edit contrast | 0.1286 | 0.1276 | +0.0010 |
| Own-caption alignment | 0.5488 | 0.5556 | −0.0068 |
| Wrong-caption control | −0.0026 | — | — |
| Encoding latency | 568–667 ms (PyTorch) | **322–385 ms** | — |
{{</ table >}}

---

## 3. Can Wren-1 plan a better video? {#wren-1}

A planner can write valid instructions and still get the physics wrong. For example, a drawer should move when the handle is pulled, but the cabinet should stay put. We trained **Wren-1** to predict what changes and what stays fixed. It starts from [Inkling-2-Mini-Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base). Of its 24 text layers, 12 share weights across three passes.

We trained a rank-16 LoRA on scene plans and counterfactual examples. Each training group contained an original scene, a change that should alter the outcome and a change that should leave it alone. We also converted training examples from the [Visual Block Counting environment](https://huggingface.co/datasets/baselabs/nibbling-environments) into text questions. The reward favored correct answers in both option orders, with an extra penalty for sensitivity to order.

**Text reasoning improved.** On 288 questions about cords, doors, drawers and props, Wren-1 answered **77.8%** correctly, up from **70.1%** for [released Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Wren got every drawer question right but scored only 36 out of 72 on doors.

We tested several checkpoints on this diagnostic, so the margin is exploratory. A whole group counts only when the model answers all three variants correctly in both orders.

{{< table title="Table 3. Forced-choice physics questions across 48 scenarios, each with three variants and two answer orders." >}}
| Planner | Correct / 288 | Accuracy | Correct in both orders | Whole groups solved |
|---|---:|---:|---:|---:|
| Inkling-2-Mini-Base | 160 / 288 | 55.6% | 70 / 144 | 2 / 48 |
| Released Inkling-2-Mini (chat) | 202 / 288 | 70.1% | 67 / 144 | 12 / 48 |
| **Wren-1 (R13 preview)** | **224 / 288** | **77.8%** | **104 / 144** | **24 / 48** |
{{</ table >}}

**The video results were mixed.** With the bridge, four-step DiT and FastVAE-1 held fixed, switching from released Mini to Wren raised the mean RBench task score from **0.382 to 0.398** across 650 requests. Long-horizon performance improved from 0.095 to 0.162, while visual reasoning fell from 0.357 to 0.324. The judge returned 9 invalid rows for Mini and 17 for Wren.

Wren produced all 198 Physics-IQ plans on the first try, but its rendered videos scored **34.57** against Mini’s **36.28**. This planner comparison used seed 123 and freshly generated plans. The [renderer benchmark below](#benchmarks) uses seed 42 and fixed plans. We’re keeping Wren in preview while we investigate where better text predictions fail to translate into motion.

---

## 4. How we reduced the diffusion transformer to four calls {#four-step-dit}

### Fix continuation drift before distillation

When we asked base PAN 2 to continue a shot, the scene could drift or wash out within the first quarter-second. We wanted to correct that behavior before the smaller model learned it.

We built a balanced set of **23,186 clips** from 51,475 validated examples. We used drops in similarity between DINOv3 features to flag 582 likely mid-clip cuts. We then trained a rank-64 LoRA on the video model for 500 steps, giving twice the weight to the clip boundary. Training mixed continuation (40%), first-frame conditioning (30%), text-to-video (25%) and first-and-last-frame conditioning (5%).

With the **1.1 GB adapter**, continuation PSNR rose from **19.2 to 33.6 dB** for four latent frames of context and from **15.4 to 31.2 dB** for eight. The adapter can also be used with the original 50-step PAN 2.

<div class="p2-sft-grid">
  <div class="p2-sft-head">
    <span></span>
    <div class="p2-sft-arm" style="grid-column:2 / span 3;">Base PAN 2 (50 steps)</div>
    <span></span>
    <div class="p2-sft-arm pop" style="grid-column:6 / span 3;">Teacher LoRA SFT (rank-64, 500 steps · releasing)</div>
    <span></span><small>0.25 s</small><small>0.5 s</small><small>1.0 s</small><span></span><small>0.25 s</small><small>0.5 s</small><small>1.0 s</small>
  </div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip A</b><span>10.3 &rarr; <em>23.9 dB</em></span></div><img src="img/teacher_sft/csf_p035_base_6.jpg" alt="Clip A base 0.25s"><img src="img/teacher_sft/csf_p035_base_12.jpg" alt="Clip A base 0.5s"><img src="img/teacher_sft/csf_p035_base_24.jpg" alt="Clip A base 1.0s"><span></span><img src="img/teacher_sft/csf_p035_sft_6.jpg" alt="Clip A SFT 0.25s"><img src="img/teacher_sft/csf_p035_sft_12.jpg" alt="Clip A SFT 0.5s"><img src="img/teacher_sft/csf_p035_sft_24.jpg" alt="Clip A SFT 1.0s"></div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip B</b><span>11.3 &rarr; <em>24.6 dB</em></span></div><img src="img/teacher_sft/csf_p041_base_6.jpg" alt="Clip B base 0.25s"><img src="img/teacher_sft/csf_p041_base_12.jpg" alt="Clip B base 0.5s"><img src="img/teacher_sft/csf_p041_base_24.jpg" alt="Clip B base 1.0s"><span></span><img src="img/teacher_sft/csf_p041_sft_6.jpg" alt="Clip B SFT 0.25s"><img src="img/teacher_sft/csf_p041_sft_12.jpg" alt="Clip B SFT 0.5s"><img src="img/teacher_sft/csf_p041_sft_24.jpg" alt="Clip B SFT 1.0s"></div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip C</b><span>11.5 &rarr; <em>25.0 dB</em></span></div><img src="img/teacher_sft/csf_p047_base_6.jpg" alt="Clip C base 0.25s"><img src="img/teacher_sft/csf_p047_base_12.jpg" alt="Clip C base 0.5s"><img src="img/teacher_sft/csf_p047_base_24.jpg" alt="Clip C base 1.0s"><span></span><img src="img/teacher_sft/csf_p047_sft_6.jpg" alt="Clip C SFT 0.25s"><img src="img/teacher_sft/csf_p047_sft_12.jpg" alt="Clip C SFT 0.5s"><img src="img/teacher_sft/csf_p047_sft_24.jpg" alt="Clip C SFT 1.0s"></div>
  <p class="p2-sft-cap">Figure 4. Each row starts from the same video prefix. Compare the first quarter-second of the continuation before and after fine-tuning.</p>
</div>

### Remove redundant blocks and precompute the fixed schedule

We skipped each of PAN 2’s 44 blocks in turn. The model was most sensitive to changes near the input and output and least sensitive around blocks 8–11. We kept block 9, removed 8, 10 and 11, and stopped updating the text stream after block 31. That removed **3.93B parameters** at a cost of 0.01 points on our zero-shot aesthetics test. More aggressive cuts cost 1.55 to 3.51 points.

With only four timesteps, we can precompute the adaptive layer normalization (AdaLN) projections for all 41 remaining blocks. An **8.1 MB lookup table** replaces 4.18B parameters. Moving the 1.09B-parameter prompt refiner outside the denoising loop lets us run it once per prompt. We also skipped two unused Qwen layers. In our regression check, these changes preserved the pruned model’s RGB output exactly.

{{< pan2-fig name="fig_dit_prune_fold_unified" title="Figure 5. The single-block test guided pruning. After folding and NVFP4 packing, DiT weights fell from 67.4 GB to 11.66 GB." >}}

{{< pan2-compression-stepper >}}

### Distill four steps and recover quality after quantization

Halving FastPAN2’s step count let us spend more on each call. We reduced VSA2 sparsity from 90% to 50%, so the fine attention path sees five times as many blocks per step.

We initialized from a 32-head PDD checkpoint and expanded the output to 128 basis functions that describe how the prediction curves within a step. We trained all four conditioning modes with [AnyFlow 2.0’s distributional trajectory regression](https://arxiv.org/abs/2612.05524), using a full-rank FP32 critic and a time shift of 9. At export, we folded the output head down to the four fixed steps, shrinking it from 201 MB to 6 MB.

Direct NVFP4 quantization made the model drift over successive steps. We used **quantization-aware distillation (QAD)** to reconstruct each block’s output, covering all 333 linear layers in the blocks. We split training evenly between text-to-video and image-to-video. After 150 steps (45 minutes on four GB200s), block reconstruction error fell 33.6%, velocity error fell 42.9% and drift at the end of a rollout fell 17.7% relative to direct quantization.

{{< pan2-pipeline-animator >}}

### What changes in the generated videos?

These single-GPU examples use precomputed bridge features for Flash. Try **0.25×** playback to check whether the yellow ball stays still when the other two collide. In the flowerpot example, Flash makes a spatial mistake. The bus passes in front of the pot when the prompt asks it to go behind.

{{< pan2-sync-compare id="pan2-sys-cmp" mode="systems" >}}

---

## 5. Benchmarks {#benchmarks}

**Renderer quality.** We kept the scene plans fixed and used Qwen3.5 and Wan2.2 for all 198 Physics-IQ clips at seed 42. The four-step NVFP4 model scored **42.57** on Physics-IQ Verified, between eight-step FastPAN2 (41.87) and 50-step PAN 2 (43.76) in this comparison. These scores use a different evaluation setup from the [original FastPAN2 report](/blogs/fastpan2/#part-6-benchmarks).

**Quantization quality.** On a small check of 12 clips across seven VBench dimensions, the NVFP4 and BF16 versions scored **74.90 and 75.01**, respectively. On World Models’ Last Exam in Physics, the scores were **0.4144 and 0.4158**.

{{< pan2-fig name="fig_benchmarks_unified" title="Figure 6. Physics-IQ Verified and pixel error on 198 clips with fixed plans. Higher Verified scores and lower pixel errors are better." >}}

**Rendering speed.** On four GB200 GPUs, we timed warm runs at 704×1248 and 24 fps from a prepared plan through compiled Qwen3.5, the DiT, parallel Wan2.2 decoding and the copy to host memory. Five seconds of video took **1.43 s**, 2.06× faster than FastPAN2 and 39.3× faster than base PAN 2. Ten seconds took **2.86 s** and 15 seconds took **4.78 s**.

{{< pan2-fig name="fig_latency_breakdown_unified" title="Figure 7. Rendering time by clip length and by stage on four GB200 GPUs. Planning time is excluded." >}}

<details class="pan2-details">
<summary>4× GB200 runtime optimizations (54 dB agreement) &amp; Blackwell kernel dispatch</summary>

1. **Fused NVLink5 Ulysses All-to-All (`FASTVIDEO_ULYSSES_A2A=auto`):** Direct NVLink5 P2P copies replace NCCL `AllToAll4D` launches across all 41 blocks.
2. **Per-shape Blackwell FP4 dispatch:** Routes `ff.fc_in` (`N>=16384`) to `cute-dsl` (6,142 TFLOPs), `ff.fc_out` (`packed_k>=8192`) to `cudnn` (5,708 TFLOPs), and attention projections to `cutlass`.
3. **Shared `to_qkv` + `to_gate_compress` input:** Fused in BF16 and quantized once in NVFP4.
4. **Rank-0 BF16 parallel VAE + pinned NVLink-C2C transfer:** Cuts host copy time from `704 ms` to `4 / 7 / 11 ms`.
5. **Compiled Qwen3.5 only (`torch.compile(dynamic=True)`):** Cuts text encoding `375 ms → 151–155 ms` while keeping the DiT eager around VSA2.
6. **Serving note:** Pass `VSA_sparsity=0.50` explicitly when calling `ForwardBatch` directly; the default `0.0` falls back to dense attention.

</details>

---

## 6. Running PAN2-Flash with FastVideo {#cookbook}

These examples use the pre-release model IDs listed below.

### Generate a clip from text

```bash
# 4× GB200 real-time serving (1.43 s for 5 s, 2.86 s for 10 s, 4.78 s for 15 s)
FASTVIDEO_ULYSSES_A2A=auto \
torchrun --nproc_per_node=4 -m release.flash_inference.run_flash_inference \
  --model FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4 --packed-nvfp4 \
  --realtime --compile-text --num-gpus 4 --num-frames 121 \
  --prompt "A white billiard ball rolls into a stationary blue ball on green felt. The blue ball moves away after contact. A third yellow ball stays still." \
  --out billiards.mp4
```

### Continue a video or interpolate between two frames

```bash
# Causal multi-frame continuation (k=4 -> 13 prefix frames; k=8 -> 29 prefix frames)
python -m release.flash_inference.run_flash_inference \
  --model FastVideo/FastVideo-PAN2-Flash-4-Step-BF16 \
  --prefix-video prefix_clip.mp4 --prefix-latent-k 4 --clamp-cond-latents \
  --prompt "The robot gripper lowers the blue cube into the tray and releases its fingers." \
  --out continued.mp4

# First-and-last-frame interpolation (isolated still anchors)
python -m release.flash_inference.run_flash_inference \
  --model FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4 --packed-nvfp4 \
  --image start.png --last-image end.png \
  --prompt "Smooth camera orbit between the two views with steady lighting." \
  --out interp.mp4
```

### Release artifacts

| Artifact | Precision &amp; Size | Target Hardware | Hugging Face |
|---|---|---|---|
| **PAN2-Flash-4-Step-NVFP4** | NVFP4 QAD (`11.66 GB` DiT) | GB200, B200/B300, RTX 5090, DGX Spark | `FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4` *(pre-release)* |
| **PAN2-Flash-4-Step-BF16** | Folded BF16 (`41.40 GB` DiT) | Hopper, Ada, Blackwell | `FastVideo/FastVideo-PAN2-Flash-4-Step-BF16` *(pre-release)* |
| **PAN2-Unified-LoRA-SFT** | Rank-64 BF16 LoRA (`1.1 GB`) | Drop-in for Base 29.2B PAN 2 | *Upcoming FastVideo HF release* |
| **FastVAE-1 + Live** | BF16 decoder (`86 MB`) | Drop-in for PAN 2, FastPAN2 &amp; Flash | *Preview release* |
| **Encoder Bridge &amp; Wren-1** | `0.52 GB` bridge + planner LoRA | Shared Inkling backbone stack | *Preview release* |

---

## 7. Video gallery {#gallery}

Look for the changing shape of the honey stream, the timing of the billiard collision and the lettering on the wooden sign.

{{< pan2-video-collage >}}

---

## Limitations

- **Hardware.** The NVFP4 path requires Blackwell. Use the 41.4 GB BF16 DiT on Hopper or Ada.
- **Sampling.** The exported timestep table and output head support exactly four steps.
- **Preview components.** Wan retains more static detail, Qwen encodes faster than the bridge, and Wren’s planning gains vary by task.
- **Reproducibility.** In 5 of 1,932 repeated GB200 runs with identical inputs, we saw small differences starting at the third DiT call with FlashInfer FP4 kernels.

## Acknowledgements

We thank the [PAN team](https://ifm.ai/pan/) at [MBZUAI’s Institute of Foundation Models](https://ifm.ai/) (IFM) and their collaborators at Carnegie Mellon University for releasing [PAN 2](https://github.com/ifm-ai/PAN2). PAN2-Flash builds on [FastPAN2](https://ifm.ai/blog/fastpan2/), a joint effort by IFM PAN and FastVideo.

We used [Thinking Machines’ Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and its base checkpoint, Alibaba’s [Wan2.2](https://github.com/Wan-Video/Wan2.2) and [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B), and Meta’s [DINOv3](https://github.com/facebookresearch/dinov3).

Our training and inference code builds on PDD from [NVIDIA FastGen](https://github.com/NVlabs/FastGen), [VSA2](https://arxiv.org/abs/2609.32882), [AnyFlow 2.0](https://arxiv.org/abs/2612.05524) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer). We thank the [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark), [VBench](https://github.com/Vchitect/VBench) and [PAN 2 evaluation](https://huggingface.co/IFM/PAN2) teams for making their benchmarks available.

We also thank [vLLM](https://vllm.ai/), [NVIDIA](https://www.nvidia.com/en-us/) and [MBZUAI](https://mbzuai.ac.ae/) for supporting FastVideo.

<style>
/* Calm editorial deck3 system — bound strictly to PaperMod's light & .dark classes */
.pan2-article {
  --p2-pop: #E8400C;
  --p2-ink: #181816;
  --p2-muted: #686762;
  --p2-border: #e4e3dd;
  --p2-surface: #f7f6f2;
}
.dark .pan2-article, body.dark .pan2-article {
  --p2-pop: #FF6333;
  --p2-ink: #ededf0;
  --p2-muted: #9b9ca4;
  --p2-border: #34363e;
  --p2-surface: #24252a;
}

.pan2-article h2 {
  font-family: "Iowan Old Style", "Charter", "Palatino Linotype", Georgia, serif;
  letter-spacing: -0.015em;
  font-weight: 600;
}
.pan2-article h3 {
  font-family: "Iowan Old Style", "Charter", Georgia, serif;
  font-weight: 600;
}
.pan2-article a { text-decoration-color: rgba(232,64,12,.38); }
.dark .pan2-article a, body.dark .pan2-article a { text-decoration-color: rgba(255,99,51,.42); }

.post-single .entry-cover { max-width: 840px; margin: 0 auto 1.35rem; }
.post-single .entry-cover img { border-radius: 5px; display: block; margin: 0 auto; border: 1px solid var(--p2-border, #e4e3dd); }
.post-single .entry-cover p { font-size: 0.82rem; color: var(--p2-muted, #686762); text-align: center; margin-top: 0.5rem; }

/* Clean top author byline */
.p2-byline {
  display:flex; align-items:baseline; flex-wrap:wrap; gap:8px;
  margin: 0.2rem 0 0.75rem; padding: 7px 0;
  border-top: 1px solid var(--p2-border); border-bottom: 1px solid var(--p2-border);
  font-size: 0.88rem; color: var(--p2-muted);
}
.p2-by-team { font-weight: 600; color: var(--p2-ink); margin-right: 4px; }
.p2-by-item a { color: var(--p2-ink); text-decoration: none; }
.p2-by-item a:hover { color: var(--p2-pop); }
.p2-by-sep { color: var(--p2-muted); }

/* Quiet inline contents strip (no sticky pill bar) */
.p2-index {
  display:flex; flex-wrap:wrap; gap:6px 16px;
  margin: 0.75rem 0 1.4rem; padding: 8px 0;
  border-bottom: 1px solid var(--p2-border);
  font-size: 0.82rem;
}
.p2-index a {
  color: var(--p2-muted); text-decoration: none;
  border-bottom: 1px solid transparent; padding-bottom: 1px;
  transition: color .15s, border-color .15s;
}
.p2-index a:hover { color: var(--p2-ink); border-bottom-color: var(--p2-pop); }

/* Flat editorial summary ledger (replaces SaaS KPI card boxes) */
.p2-ledger {
  display:grid; grid-template-columns:repeat(4, minmax(0,1fr));
  margin: 1.3rem 0 1.6rem;
  border-top: 1.5px solid var(--p2-ink);
  border-bottom: 1px solid var(--p2-border);
}
@media (max-width:680px){ .p2-ledger { grid-template-columns:repeat(2, minmax(0,1fr)); } }
.p2-led-cell { padding: 12px 12px 12px 0; }
.p2-led-cell + .p2-led-cell { border-left: 1px solid var(--p2-border); padding-left: 12px; }
@media (max-width:680px){
  .p2-led-cell:nth-child(3) { border-left: 0; padding-left: 0; border-top: 1px solid var(--p2-border); }
  .p2-led-cell:nth-child(4) { border-top: 1px solid var(--p2-border); }
}
.p2-led-num {
  display:block; font-family:"Iowan Old Style","Charter",Georgia,serif;
  font-size: 1.65rem; font-weight: 600; line-height: 1.12;
  color: var(--p2-ink); font-variant-numeric: tabular-nums;
}
.p2-led-cell.pop .p2-led-num { color: var(--p2-pop); }
.p2-led-txt { display:block; font-size: 0.77rem; line-height: 1.42; margin-top: 5px; color: var(--p2-muted); }

/* Inline SVG figure wrapper */
.p2-fig { margin: 1.55rem 0 1.75rem; }
.p2-fig-stage { width: 100%; }
.p2-fig-cap {
  margin-top: 8px; padding-top: 7px; border-top: 1px solid var(--p2-border);
  font-size: 0.82rem; line-height: 1.5; color: var(--p2-muted);
}

/* Teacher SFT before/after grid (clean hairline framing, no outer box) */
.p2-sft-grid {
  margin: 1.45rem 0 1.65rem; padding: 12px 0;
  border-top: 1px solid var(--p2-border); border-bottom: 1px solid var(--p2-border);
}
.p2-sft-head, .p2-sft-row { display:grid; grid-template-columns:104px repeat(3,1fr) 12px repeat(3,1fr); gap:5px; align-items:center; }
.p2-sft-head { margin-bottom:6px; text-align:center; }
.p2-sft-arm {
  font-size: 11.5px; font-weight: 600; color: var(--p2-ink);
  border-bottom: 1.5px solid var(--p2-ink); padding-bottom: 4px;
}
.p2-sft-arm.pop { color: var(--p2-pop); border-bottom-color: var(--p2-pop); }
.p2-sft-head small { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:9.6px; color:var(--p2-muted); }
.p2-sft-row { margin-top:5px; }
.p2-sft-row img { width:100%; border-radius:2px; display:block; }
.p2-sft-lbl b { display:block; font-family:"Iowan Old Style","Charter",Georgia,serif; font-size:0.88rem; font-weight:600; color:var(--p2-ink); }
.p2-sft-lbl span { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:9.3px; color:var(--p2-muted); }
.p2-sft-lbl em { font-style:normal; color:var(--p2-pop); font-weight:600; }
.p2-sft-cap { margin:10px 0 0; font-size:0.81rem; line-height:1.5; color:var(--p2-muted); }
@media (max-width:640px) { .p2-sft-head, .p2-sft-row { grid-template-columns:68px repeat(3,1fr) 6px repeat(3,1fr); gap:3px; } }

.pan2-article .pan2-details { margin:1.1rem 0; padding:10px 0; border-top:1px solid var(--p2-border); border-bottom:1px solid var(--p2-border); }
.pan2-article .pan2-details summary { cursor:pointer; font-weight:600; font-size:0.9rem; color:var(--p2-ink); }
</style>
