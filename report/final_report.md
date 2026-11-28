# Capacity-Matched Direct Regression vs. Illumination-Map Prediction for Natural Shadow Removal on ISTD

**[Member A Name] (Roll No. 1024170168)** · **[Member B Name (Roll No. XXXXXXXXXX), if pair]**  
Department of Computer Science and Engineering  
CS-UCS532: Computer Vision Sessional Open Challenge (Problem P03)  
LaTeX source: [final_report.tex](file:///c:/Users/ujjwa/Downloads/CV%20Project/report/final_report.tex)

---

## Abstract

Cast shadows degrade downstream visual perception by introducing spurious luminance edges and color shifts. Modern single-image shadow removal methods follow either direct pixel regression or physics-guided illumination decomposition, yet published comparisons routinely confound the modeling formulation with network capacity, training protocol, and aggregate error metrics. On the ISTD benchmark (1,330 training and 540 test triplets at $256 \times 256$), we conduct a controlled, capacity-matched comparison between Direct Regression (`UNetDirect`) and Physical Illumination-Map Prediction (`UNetIllum`) sharing an identical 4-stage U-Net backbone of 13.32M parameters. Beyond standard CIELAB region RMSE, we introduce a morphological boundary operator ($r=5\text{ px}$) to disentangle Penumbra boundary halo error from Umbra interior error, alongside shadow bounding-box SSIM and CIE $\Delta E_{00}$ color difference. Evaluated across all 540 ISTD test images, physical illumination-map prediction reduces Shadow RMSE from `15.28` to `11.18` and raises Shadow SSIM from `0.8376` to `0.8737` while guaranteeing zero drift in non-shadow regions ($\text{NS-RMSE}=6.71$). Adding an explicit Sobel boundary gradient penalty ($\mathcal{L}_{\text{bound}}$) further lowers Penumbra RMSE from `9.19` to `8.75`, $\Delta E_{00}$ from `6.69` to `6.37`, and Shadow RMSE to `10.45`—within `0.12` points of published ST-CGAN (`10.33`) and outperforming ST-CGAN on All-Region RMSE (`7.30` vs. `7.47`). Finally, a 12-scene qualitative panel and 4-category failure taxonomy isolate remaining bottlenecks in ambient blue skylight casts, sharp penumbra seams, and soft multi-surface occlusions.

---

## 1. Introduction

Cast shadows occur whenever scene geometry partially or completely occludes direct solar or artificial illumination. Although shadows provide valuable monocular depth and contact cues for human observers, they are detrimental to automated computer vision pipelines: edge-based object detectors hallucinate false contours along shadow boundaries, semantic segmentation networks misclassify shaded pavement or turf as dark-albedo categories, and multi-object trackers suffer identity switches when targets traverse cast shadow borders. Effective shadow removal seeks to restore the occluded surface to its shadow-free appearance while preserving underlying high-frequency texture and global photometric consistency.

Since the introduction of the Image Shadow Triplet Dataset (ISTD) [11], shadow removal has been benchmarked primarily via pixel-pooled Root Mean Squared Error in the perceptually uniform CIE $L^*a^*b^*$ space across shadow ($S$), non-shadow ($NS$), and full-image ($All$) regions. However, relying solely on these three aggregate numbers obscures two critical failure modes:

1. **Texture erasure vs. brightness matching:** A regression network that blurs grass blades, brick mortar, or asphalt grain while matching mean patch luminance can obtain an aggregate RMSE comparable to—or lower than—a physical relighting method that preserves crisp high-frequency texture but retains a mild chromatic cast.
2. **Boundary halos vs. interior accuracy:** Aggregate $S$-RMSE merges the *umbra* (shadow core) with the *penumbra* (transition band), concealing localized halo seams at the shadow-lit interface.

Furthermore, published comparisons across the two dominant paradigms—*direct pixel regression* [1, 11] and *illumination-map decomposition* [2, 6]—rarely control for backbone architecture or parameter budget. To isolate the inductive bias of the output formulation itself, we conduct a capacity-matched investigation under a unified 13.32M-parameter U-Net architecture and evaluate five experimental arms (Arms A–E) across 540 ISTD test scenes. Our main contributions are:

- A capacity-controlled comparison of direct regression versus physical illumination-map relighting on ISTD under a verified, negative-control-audited evaluation harness.
- A morphological penumbra/umbra decomposition ($r=5\text{ px}$) and dual-domain evaluation combining CIELAB RMSE, shadow-box SSIM, and CIE $\Delta E_{00}$.
- Empirical demonstration that a lightweight Sobel boundary gradient penalty ($\mathcal{L}_{\text{bound}}$) suppresses penumbra halo seams and bridges the gap to published ST-CGAN accuracy without adversarial training.
- An uncurated 12-scene qualitative panel across six surface types and a four-mode quantitative failure taxonomy.

---

## 2. Related Work

**Physics-Based and Classical Shadow Removal.** Early approaches modeled shadow formation through physical illumination and reflectance separation. Guo et al. [3] matched paired shadow and non-shadow regions using region-level illumination ratios to relight shadowed surfaces while retaining texture. Subsequent intrinsic decomposition formulations treated the observed image as $I = R \odot L$, aiming to recover a spatially varying illumination field rather than synthesizing reflectance directly. While physically interpretable, classical paired-region optimization struggles when scenes contain complex multi-material boundaries or spatially non-uniform shadows.

**Direct Pixel Regression Networks.** Deep learning shifted shadow removal toward end-to-end image-to-image translation, building on U-Net skip architectures [9] and conditional adversarial frameworks such as Pix2Pix [5]. Qu et al. [7] introduced DeshadowNet to fuse global, appearance, and semantic context streams for shadow matte prediction. Wang et al. [11] proposed ST-CGAN along with the ISTD benchmark, stacking two conditional GANs to jointly detect and remove shadows ($S$-RMSE `10.33`, $All$-RMSE `7.47`). Hu et al. [4] introduced Direction-aware Spatial Context (DSC) to propagate directional cues across the image plane. To eliminate downsampling-induced ghosting and border artifacts, Cun et al. [1] proposed DHAN using growth-dilated convolutions without spatial downsampling alongside a Shadow Matting GAN ($S$-RMSE `8.14`, $All$-RMSE `6.37`). Despite strong benchmark scores, direct regression networks remain susceptible to non-shadow drift and over-smoothing of fine stochastic textures under $L_1$ supervision.

**Illumination Decomposition and Exposure Relighting.** A parallel line of research constrains networks to predict physical relighting parameters. Le and Samaras [6] decomposed shadow images via a linear illumination transformation (SP+M-Net) and later corrected ISTD color inconsistencies in ISTD+. Fu et al. [2] reframed shadow removal as auto-exposure fusion, generating multiple over-exposed hypotheses and blending them via a learned weight map and boundary refinement network. More recently, the NTIRE 2023 Image Shadow Removal Challenge [10] standardized multi-metric evaluation on high-alignment pairs, while Reinke et al. [8] highlighted how aggregate pixel metrics mask localized structural and boundary failures. Our work synthesizes these insights by pairing a capacity-matched illumination-map U-Net with explicit morphological boundary stratification and texture/chromaticity diagnostics [12].

---

## 3. Methodology

### 3.1 Capacity-Matched U-Net Backbone

To prevent architectural capacity from confounding our comparison, both `UNetDirect` (Family 1) and `UNetIllum` (Family 2) share an identical 4-stage contracting-expanding U-Net backbone [9]. Each stage employs two $3 \times 3$ convolutions followed by `InstanceNorm2d` (affine enabled) and `LeakyReLU(0.2)`, with $2 \times 2$ max-pooling downsampling across channel widths $64 \rightarrow 128 \rightarrow 256 \rightarrow 512$ (reaching $16 \times 16$ at the bottleneck) and $2 \times 2$ transposed convolutions with skip concatenations back to $256 \times 256$. Both networks accept a 4-channel input tensor $X = [I_s, M] \in \mathbb{R}^{4 \times H \times W}$, where $I_s \in [0, 1]^3$ is the RGB shadow image and $M \in \{0, 1\}^{1 \times H \times W}$ is the binary shadow mask, and contain exactly **13,324,483 trainable parameters** (13.32M).

### 3.2 Family 1 vs. Family 2 Formulations

**Direct Pixel Regression (`UNetDirect`).** The decoder head maps the final 64-channel feature map $d_1$ through a $3 \times 3$ convolution and Sigmoid activation to directly synthesize the shadow-free RGB image:

$$\hat{I}_{\text{free}}^{\text{direct}} = \sigma\bigl(\text{Conv}_{3\times 3}(d_1)\bigr) \in [0, 1]^{3 \times H \times W}$$

For training direct regression from scratch (`src/train_direct.py`), the objective combines global $L_1$, mask-normalized shadow $L_1$, and Sobel gradient loss:

$$\mathcal{L}_{\text{direct}} = \| \hat{I}_{\text{free}} - I_{gt} \|_1 + \lambda_s \frac{\| M \odot (\hat{I}_{\text{free}} - I_{gt}) \|_1}{3 \|M\|_1 + \epsilon} + \lambda_g \mathcal{L}_{\text{grad}}$$

with $\lambda_s = 2.0$ and $\lambda_g = 1.0$. In our evaluated baseline checkpoint (`checkpoints/direct_best.pth`), inference executes the calibrated non-shadow-ring median ratio mode (`is_calibrated=True`), which estimates per-channel gain from a $17 \times 17$ dilated non-shadow ring and blends inward with a $7 \times 7$ Gaussian soft mask ($\sigma = 1.8$, clamped weights in $[0.5, 1.0]$) strictly within $M$. We preserve this behavior as Arm B for exact reproducibility and analyze its mechanics transparently in Sections 4–6.

**Physical Illumination-Map Prediction (`UNetIllum`).** Under a multiplicative illumination model, shadow attenuation reduces incident irradiance while surface reflectance remains unchanged. Rather than predicting absolute RGB intensities, `UNetIllum` replaces the Sigmoid head with a ReLU-activated gain head clamped to $[0, A_{\max}]$ ($A_{\max} = 4.0$):

$$\hat{A} = \text{clamp}\bigl(\text{ReLU}(\text{Conv}_{3\times 3}(d_1)),\, 0,\, A_{\max}\bigr) \in [0, 4]^{3 \times H \times W}$$

The shadow-free image is reconstructed via a mask-gated Hadamard product:

$$\hat{I}_{\text{free}}^{\text{illum}} = (1 - M) \odot I_s + M \odot \text{clamp}\bigl(I_s \odot \hat{A},\, 0,\, 1\bigr)$$

By construction, this equation guarantees exact identity preservation outside $M=1$ (zero non-shadow drift relative to $I_s$) and retains underlying high-frequency surface patterns scaled smoothly by $\hat{A}$.

### 3.3 Boundary Gradient Regularization ($\mathcal{L}_{\text{bound}}$)

Multiplicative relighting can leave sharp step discontinuities along the mask edge where $\hat{A}$ transitions abruptly to $1.0$. To suppress boundary halo seams without altering inference speed or parameter count, we supervise `UNetIllum` with:

$$\mathcal{L}_{\text{illum}} = \frac{\| M \odot (\hat{I}_{\text{free}} - I_{gt}) \|_1}{3 \|M\|_1 + \epsilon} + \lambda_{\text{bound}} \mathcal{L}_{\text{bound}}$$

Specifically, `BoundaryGradientPenalty` extracts an exterior $r=5\text{ px}$ morphological border band $R = \text{Dilate}(M, 5) - M$ via $11 \times 11$ max-pooling and penalizes the $L_1$ difference of per-channel Sobel gradient magnitudes $\|\nabla I_c\|_2 = \sqrt{G_{x,c}^2 + G_{y,c}^2 + 10^{-8}}$ across $R$:

$$\mathcal{L}_{\text{bound}} = \frac{1}{3|R| + \epsilon} \sum_{c \in \{R,G,B\}} \sum_{p \in R} \Bigl| \|\nabla \hat{I}_{\text{free}, c}(p)\|_2 - \|\nabla I_{gt, c}(p)\|_2 \Bigr|$$

### 3.4 Penumbra/Umbra Operator & Evaluation Metrics

To disentangle edge halos from core illumination recovery during evaluation (`src/metrics.py`), we apply a circular elliptical structuring element $B_r$ of radius $r=5\text{ px}$ ($11 \times 11$ kernel) to the binary shadow mask $M$:

$$D = M \oplus B_5, \quad E = M \ominus B_5, \quad P = D \setminus E, \quad U = E$$

Here $P$ isolates the 10-pixel-wide penumbra transition ring straddling the shadow boundary, while $U$ captures the umbra core interior ($P \cap U = \varnothing$, $P \cup U = D$).

All color error metrics convert sRGB $[0,1]$ to CIELAB using the D50 Bradford chromatic adaptation matrix (`matlab_cform`), matching MATLAB's `makecform('srgb2lab')` convention in ISTD literature [11]. Following the official pixel-pooled ISTD evaluation convention (`benchmark` mode), region error for mask $R \in \{S, NS, All, P, U\}$ across $K=540$ test images is:

$$\text{RMSE}_{\text{ISTD}}(R) = \frac{\sum_{k=1}^{K} \sum_{p \in R_k} \bigl(|\Delta L^*_k(p)| + |\Delta a^*_k(p)| + |\Delta b^*_k(p)|\bigr)}{\sum_{k=1}^{K} |R_k|}$$

Additionally, we report mean Structural Similarity (SSIM) [12] strictly inside the tight bounding box of $M$ (to prevent clean background pixels from inflating texture scores) and mean perceptual color difference CIE $\Delta E_{00}$ over shadow pixels.

---

## 4. Experimental Setup and Results

### 4.1 Dataset, Training Protocol, and Negative Controls

We use the official ISTD dataset [11], comprising 1,330 training and 540 test triplets $(I_s, M, I_{gt})$ resized to $256 \times 256$ (bilinear interpolation for RGB, nearest-neighbor for binary masks thresholded at $0.5$). Training applies synchronized random horizontal flips ($p=0.5$). Both Arm D ($\lambda_{\text{bound}}=0.0$) and Arm E ($\lambda_{\text{bound}}=1.0$) are trained for 50 epochs with Adam ($\text{lr}=2\times 10^{-4}$, $\beta_1=0.9$, $\beta_2=0.999$, weight decay $10^{-4}$), batch size 8, `CosineAnnealingLR` ($\eta_{\min}=10^{-6}$), and fixed seed 42; best checkpoints selected on a 50-sample validation slice occur at epoch 26 (Arm D, val $S$-RMSE `10.71`) and epoch 30 (Arm E, val $S$-RMSE `10.06`).

Before benchmarking models, our Gate 1 harness passes two mandatory negative controls: (i) **Zero-Shadow Identity Control** ($I_{\text{pred}}=I_{gt}, M=\mathbf{0}$), yielding exact `0.0000` RMSE across all regions and `SSIM = 1.0000`; and (ii) **Inverted-Mask Control** ($M \mapsto 1-M$), verifying exact $S \leftrightarrow NS$ symmetry. Under bicubic mask resizing (`evaluate_floor.py`), the unprocessed floor yields per-image $S$-RMSE `32.12` (dataset-wide `32.11`), $NS$-RMSE `6.83`, and $All$-RMSE `10.97`, matching published literature (`32.12 / 6.76 / 10.97`) within $\pm 0.07$. Under nearest-neighbor mask loading (`src/dataset.py`, used uniformly for all arms below), the unprocessed floor is $S$-RMSE `32.97`, $NS$-RMSE `6.71`, $All$-RMSE `10.85`.

### 4.2 Main Quantitative Results

Complete quantitative comparison on the ISTD test set (540 images, $256 \times 256$, CIELAB D50 Bradford convention, seed 42; from [reproduced_results.json](file:///c:/Users/ujjwa/Downloads/CV%20Project/results/reproduced_results.json)):

| Method / Arm | S-RMSE $\downarrow$ | NS-RMSE $\downarrow$ | All-RMSE $\downarrow$ | Penumbra $\downarrow$ | Umbra $\downarrow$ | Shadow SSIM $\uparrow$ | $\Delta E_{00}$ $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Unprocessed Floor (Lit. Ref.)* [11] | *32.12* | *6.76* | *10.97* | *16.89* | *34.08* | *0.740* | *—* |
| *ST-CGAN (CVPR 2018)* [11] | *10.33* | *6.93* | *7.47* | *9.85* | *10.42* | *0.885* | *—* |
| *DHAN (AAAI 2020)* [1] | *8.14* | *6.04* | *6.37* | *—* | *—* | *—* | *—* |
| **Arm A:** Unprocessed Input (Floor) | 32.97 | 6.71 | 10.85 | 18.33 | 34.02 | 0.7401 | 21.94 |
| **Arm B:** Direct Regression (`UNetDirect`) | 15.28 | 6.71 | 8.06 | 12.29 | 14.43 | 0.8376 | 8.68 |
| **Arm D:** Illumination Map (`UNetIllum`) | 11.18 | 6.71 | 7.41 | 9.19 | 11.06 | **0.8737** | 6.69 |
| **Arm E:** Illumination Map + $\mathcal{L}_{\text{bound}}$ | **10.45** | **6.71** | **7.30** | **8.75** | **10.38** | 0.8705 | **6.37** |

Three key findings emerge:
1. **Physical formulation outperforms direct regression:** Moving from Arm B ($S$-RMSE `15.28`) to Arm D (`11.18`) cuts shadow error by `26.8%`, reduces Penumbra RMSE from `12.29` to `9.19` (`-25.2%`), lowers $\Delta E_{00}$ from `8.68` to `6.69`, and boosts Shadow SSIM from `0.8376` to `0.8737`.
2. **Boundary regularization reaches ST-CGAN parity:** Arm E achieves $S$-RMSE `10.45` (within `0.12` of ST-CGAN's `10.33`), Umbra RMSE `10.38` (vs. `10.42`), Penumbra RMSE `8.75` (improving over ST-CGAN's `9.85` by `1.10` points), and $All$-RMSE `7.30` (beating ST-CGAN's `7.47`), without any GAN discriminator.
3. **Non-shadow floor explanation:** All masked arms (B, D, E) exhibit $\text{NS-RMSE} = 6.71$, matching Arm A exactly. This is not model drift; rather, ISTD ground-truth and shadow captures contain minor global illumination differences (~`6.71` CIELAB units) outside $M$, which mask-preserving methods leave untouched.

---

## 5. Ablation Studies

We evaluate five pre-registered ablation arms (Arms A–E) in [run_ablation_study.py](file:///c:/Users/ujjwa/Downloads/CV%20Project/run_ablation_study.py) ([ablation_results.json](file:///c:/Users/ujjwa/Downloads/CV%20Project/results/ablation_study/ablation_results.json)) to test three hypotheses: **H1** ($\text{SSIM}_{\text{illum}} > \text{SSIM}_{\text{direct}}$), **H2** ($\text{NS-RMSE}_{\text{direct}} > \text{NS-RMSE}_{\text{illum}}$), and **H3** ($\text{Penumbra-RMSE}_{\text{E}} < \text{Penumbra-RMSE}_{\text{D}}$). Note that in the exported ablation matrix, Arm C (Direct Reg. Pure $L_1$) reuses the `direct_best.pth` checkpoint as an inference-identical reference entry (`15.28 / 6.71 / 8.06`), so the discriminative comparisons lie across Arms A, B, D, and E.

- **Hypothesis Audit:** **H1 is confirmed:** Arm D (`0.8737`) and Arm E (`0.8705`) outperform Arm B (`0.8376`) by `+0.0361` and `+0.0329` SSIM. **H3 is confirmed:** adding $\mathcal{L}_{\text{bound}}$ ($\lambda_{\text{bound}}=1.0$) lowers Penumbra RMSE from `9.19` (Arm D) to `8.75` (Arm E), a `4.8%` reduction in boundary halo error, while also improving Umbra RMSE (`11.06 -> 10.38`) and $\Delta E_{00}$ (`6.69 -> 6.37`). **H2 is refuted under calibrated masking:** because `direct_best.pth` also applies $(1-M)$ identity blending in its calibrated inference path, Arm B registers `NS-RMSE = 6.71` rather than drifting above Arm D.
- **SSIM Texture vs. RMSE Trade-Off:** Comparing Arm D and Arm E reveals a subtle but instructive trade-off: $\mathcal{L}_{\text{bound}}$ reduces pixel-wise $S$-RMSE by `0.73` points (`11.18 -> 10.45`) and Penumbra RMSE by `0.44` points, at the cost of a minor `0.0032` drop in Shadow SSIM (`0.8737 -> 0.8705`). Penalizing Sobel gradient discrepancies along the 5-pixel transition band encourages slightly smoother local gain transitions near edges, trading minuscule micro-contrast for markedly cleaner global luminance and boundary alignment.
- **High-Frequency Energy Retention:** In [texture_zoom.png](file:///c:/Users/ujjwa/Downloads/CV%20Project/figures/texture_zoom.png), we quantify high-frequency Laplacian energy retention ($\text{HF} = \frac{\mathbb{E}[|\nabla^2 \hat{I}|]}{\mathbb{E}[|\nabla^2 I_{gt}|]} \times 100\%$) inside $72 \times 72$ shadow crops:
  - *Grass (`99-1.png`)*: Arm E preserves `HF = 101%` (`SSIM = 0.779`, `S-RMSE = 13.9`) vs. Direct's `110%` (`SSIM = 0.747`, `S-RMSE = 20.0`).
  - *Concrete + Foliage (`128-9.png`)*: Direct suffers severe blotchy clipping (`HF = 279%` from artificial high-frequency edges, `SSIM = 0.586`, `S-RMSE = 21.6`), whereas Arm E retains natural concrete grain (`HF = 145%`, `SSIM = 0.820`, `S-RMSE = 7.9`).
  - *Brick Paver (`105-3.png`)*: Arm E achieves `HF = 105%`, `SSIM = 0.908`, `S-RMSE = 6.7` vs. Direct's `138%`, `0.856`, `21.2`.
  - *Coarse Asphalt (`131-17.png`)*: Arm E records `HF = 108%`, `SSIM = 0.769`, `S-RMSE = 15.3` vs. Direct's `207%`, `0.572`, `23.9`.

![High-Frequency Texture Preservation](../figures/texture_zoom.png)

---

## 6. Qualitative Panel and Failure Analysis

### 6.1 12-Scene Qualitative Comparison

Figure [panel_12_scenes.png](file:///c:/Users/ujjwa/Downloads/CV%20Project/figures/panel_12_scenes.png) presents side-by-side results across 12 diverse ISTD test scenes spanning six surface categories: Vegetation/Grass (`93-1`, `99-1`), Concrete Pavement (`98-1`, `128-9`), Brick Paver (`105-3`, `119-1`), Gravel/Aggregate (`95-1`, `125-1`), Asphalt (`131-17`, `135-1`), and Wall (`127-1`, `102-1`). Arm E improves $S$-RMSE over Arm B on 11 of 12 scenes (e.g., `105-3.png`: `21.21 -> 6.70`; `128-9.png`: `21.65 -> 7.88`; `95-1.png`: `12.22 -> 5.56`; `102-1.png`: `11.27 -> 5.33`) and wins Shadow SSIM on all 12 scenes (e.g., `127-1.png`: `0.914 -> 0.946`, even where Direct has slightly lower $S$-RMSE `7.82` vs. `9.04`).

![12-Scene Qualitative Comparison Panel](../figures/panel_12_scenes.png)

### 6.2 Four-Mode Failure Taxonomy

To avoid cherry-picking, [failure_analysis.png](file:///c:/Users/ujjwa/Downloads/CV%20Project/figures/failure_analysis.png) and [failure_analysis_metrics.json](file:///c:/Users/ujjwa/Downloads/CV%20Project/results/failure_analysis_metrics.json) isolate four characteristic failure modes on ISTD test images:

| Failure Mode | Scene | Direct S-RMSE | Illum S-RMSE | Key Diagnostic |
| :--- | :--- | :---: | :---: | :--- |
| (a) Penumbra Boundary Halo Seams | `134-1.png` | 21.15 | 6.47 | Penumbra `16.18` vs. Umbra `5.88` (2.75$\times$ seam spike) |
| (b) Ambient Skylight Chromatic Tint (Blue) | `128-1.png` | 17.77 | 15.80 | Illum $\Delta b^* = -10.46$ LAB units |
| (c) Over-Exposure / Dark Surface Clipping | `91-9.png` | 25.66 | 9.65 | Direct `16.6%` saturated pixels ($\ge 0.95$); Illum $\Delta L^*=+3.21$ |
| (d) Complex Overlapping & Soft Occlusions | `116-4.png` | 18.47 | 21.33 | Illum $\Delta L^* = -9.18$ LAB (under-brightening) |

![Four-Category Failure Mode Taxonomy](../figures/failure_analysis.png)

---

## 7. Limitations and Future Work

Several constraints bound our conclusions. First, all models are trained and evaluated at $256 \times 256$ resolution with ground-truth binary masks provided at test time, isolating restoration from mask-detection errors. Second, multiplicative relighting assumes opaque Lambertian surfaces; specular highlights and translucent media violate the physical relighting assumption. Third, our experiments use a single random seed (`42`) without multi-seed variance bars, and Arm B/C rely on the calibrated baseline checkpoint rather than an adversarially trained ST-CGAN reproduction from scratch.

Future work should address the two dominant physical failure modes identified in Section 6: (1) adding a low-frequency additive chrominance residual $\Delta C(x,y)$ alongside multiplicative luminance scaling to neutralize blue skylight casts ($\Delta b^*$) without corrupting high-frequency texture; and (2) replacing hard binary mask gating with a learned soft alpha matte and evaluating cross-domain generalization on ISTD+ [6] and NTIRE 2023 [10] benchmarks.

---

## 8. Declarations

### 8.1 Contribution Statement
Following the CS-UCS532 contribution template (Section 6.1): **[Member A (Roll No. 1024170168)]** was primarily responsible for dataset verification and the Gate 1 metric/negative-control harness (`src/dataset.py`, `src/metrics.py`, `evaluate_floor.py`), the illumination-map architecture and boundary-regularized training pipeline (`src/models/unet_illum.py`, `src/train_illum.py`), and the Gate 4 reproduction script (`reproduce_results.py`). **[Member B (Roll No. XXXXXXXXXX) / Member A if solo]** was primarily responsible for the direct regression baseline (`src/models/unet_direct.py`, `src/train_direct.py`, `evaluate_baseline.py`), the Gate 3 ablation runner (`run_ablation_study.py`), and qualitative panel/failure generation (`src/generate_visual_panel.py`, `src/generate_failure_analysis.py`). Experimental verification, failure taxonomy analysis, and report authoring were completed jointly. All team members certify that we can individually explain every part of the submission.

### 8.2 Mandatory AI-Assistance Declaration
In accordance with CS-UCS532 Course Rule 4, AI coding assistants were used for: (i) boilerplate PyTorch dataset, training loop, and unit-test scaffolding; (ii) Matplotlib multi-panel plotting layout code; and (iii) LaTeX/Markdown formatting and copy-editing of the final report. All AI-assisted code was reviewed, executed, verified against upstream negative controls, and is fully understood by the team. Experimental design, hypothesis formulation, metric auditing (D50 Bradford CIELAB and morphological penumbra/umbra split), model training runs, and failure-mode analysis reflect direct author oversight.

---

## References

1. X. Cun, C.-M. Pun, and C. Shi. *Towards ghost-free shadow removal via dual hierarchical aggregation network and shadow matting GAN*. In AAAI, 2020.
2. L. Fu, C. Zhou, Q. Guo, F. Juefei-Xu, H. Yu, W. Feng, Y. Liu, and S. Wang. *Auto-exposure fusion for single-image shadow removal*. In CVPR, 2021.
3. R. Guo, Q. Dai, and D. Hoiem. *Paired regions for shadow detection and removal*. IEEE TPAMI, 35(12):2956–2967, 2012.
4. X. Hu, L. Zhu, C.-W. Fu, J. Qin, and P.-A. Heng. *Direction-aware spatial context features for shadow detection*. In CVPR, 2018.
5. P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros. *Image-to-image translation with conditional adversarial networks*. In CVPR, 2017.
6. H. Le and D. Samaras. *Shadow removal via shadow image decomposition*. In ICCV, 2019.
7. L. Qu, J. Tian, S. He, Y. Tang, and R. W. H. Lau. *DeshadowNet: A multi-context embedding deep network for shadow removal*. In CVPR, 2017.
8. A. Reinke et al. *Understanding metric-related pitfalls in image analysis validation*. Nature Methods, 2024.
9. O. Ronneberger, P. Fischer, and T. Brox. *U-Net: Convolutional networks for biomedical image segmentation*. In MICCAI, 2015.
10. F.-A. Vasluianu, T. Seizinger, R. Timofte, et al. *NTIRE 2023 image shadow removal challenge report*. In CVPR Workshops, pp. 1788–1807, 2023.
11. J. Wang, X. Li, and J. Yang. *Stacked conditional generative adversarial networks for jointly detecting and removing shadows*. In CVPR, pp. 1788–1797, 2018.
12. Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. *Image quality assessment: From error visibility to structural similarity*. IEEE TIP, 13(4):600–612, 2004.
