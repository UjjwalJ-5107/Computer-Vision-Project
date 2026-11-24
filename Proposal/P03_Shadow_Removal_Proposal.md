# Direct Regression vs. Illumination-Map Prediction for Natural Shadow Removal
**Does Physical Formulation Prevent Texture Loss and Boundary Halos on the ISTD Benchmark?**

| Field | Detail |
| :--- | :--- |
| **Problem** | P03 — Shadow Removal for Natural Images [Challenging] |
| **Datasets** | ISTD (primary, 1,870 triplets: 1,330 train / 540 test); self-captured real-world scenes (qualitative generalisation test) |
| **Scale** | 1,870 image triplets (shadow image, shadow mask, shadow-free ground truth) at 256×256 standard benchmark resolution |
| **Baselines** | ST-CGAN (primary published baseline, Wang et al. CVPR 2018); Unprocessed shadow input (floor reference) |
| **Reproduction target** | Match published ST-CGAN numbers on ISTD test set: Shadow RMSE ≤ 10.33, Non-shadow RMSE ≤ 6.93, All RMSE ≤ 7.47 (LAB color space) |
| **Deliverable** | CS-UCS532 sessional report in CVPR two-column format (4–6 pages); one-command reproduction script; clean private Git repository |
| **Duration** | 7 weeks (Week 3 to Week 9); mandatory checkpoint at Week 6 |

---

## 1. Motivation and Central Idea

Shadows are ubiquitous in outdoor natural scenes, formed whenever light from the sun or sky is occluded by scene geometry. While shadows provide human observers with depth cues, they are catastrophic for downstream computer vision systems: object detectors hallucinate spurious contours at shadow boundaries, semantic segmentation models confuse shadow regions with dark-toned semantic classes, and tracker identities switch or break. Shadow removal aims to eliminate cast shadows and restore the underlying surface to its appearance under ambient illumination, recovering both fine texture and global illumination consistency.

The benchmark that defined deep shadow removal is the **ISTD dataset** (Wang et al., CVPR 2018). Virtually every major paper in the NTIRE shadow removal literature trains and tests on ISTD, reporting Root Mean Squared Error (RMSE) in the LAB color space over three regions: the shadow region ($S$), the non-shadow region ($NS$), and the whole image ($All$).

### The problem with current evaluation and methods
The literature has split into two fundamentally divergent modelling philosophies:
1. **Direct Pixel Regression**: Networks (such as Pix2Pix, ST-CGAN, and DHAN) formulate shadow removal as direct image-to-image translation. Given a shadow image $I_{s}$ and a binary mask $M$, a deep encoder-decoder directly regresses the RGB/LAB values of the shadow-free image $I_{free}$. Because these networks minimize pixel-wise $L_1$ or $L_2$ losses, they tend to over-smooth high-frequency surface textures (such as grass, asphalt, and wood grain) and suffer from visible chromatic artifacts and penumbra "halos" along shadow boundaries.
2. **Illumination-Map / Physical Relighting Formulation**: Rooted in intrinsic image decomposition ($I = R \odot L$), these methods assume that the surface reflectance $R$ is invariant across illumination, and that shadows primarily attenuate the illumination field. Rather than hallucinating pixels from scratch, the network predicts an explicit spatial illumination scaling map $A$ (or relighting ratio map) such that $I_{free} \approx I_s \odot A$. While theoretically preserving underlying textures, physical models can struggle when ambient skylight introduces wavelength-dependent chromatic shifts (blue ambient skylight in shadows), causing persistent color casts.

Crucially, **the standard aggregate RMSE metric completely obscures these trade-offs**. A direct regression model that completely washes out grass texture but matches the average brightness of the patch can score an identical or superior RMSE to a physical relighting method that preserves pristine leaf texture but suffers a slight 2-degree chromatic tint. Furthermore, aggregate numbers conceal whether errors are concentrated at the **penumbra boundary** (the transition zone where partial occlusion creates gradients) or across the **umbra interior** (the uniform core of the shadow).

### The central idea of this proposal
Rather than introducing yet another complex, uninterpretable network architecture, this study performs a **controlled comparative investigation** between direct pixel regression and explicit illumination-map prediction on the identical ISTD benchmark under matched capacity. 

We ask three concrete, discriminative questions:
1. Under identical backbone capacity and training protocol, does explicit illumination-map prediction preserve high-frequency surface texture significantly better than direct regression, and does direct regression suffer from severe texture loss?
2. Are errors predominantly located at the penumbra boundary (halo artifacts) or in the shadow interior (umbra), and which formulation minimizes boundary discontinuity?
3. Can a simple boundary-aware loss or gradient constraint close the gap for the weaker method without adding millions of parameters?

---

## 2. Objectives

### Primary objectives
* **O1: Faithful Baseline Reproduction.** Reproduce the published ST-CGAN baseline on the official ISTD test set (540 images) and verify that our evaluation pipeline matches published LAB RMSE numbers within $\pm 0.5$ RMSE.
* **O2: Controlled Formulation Comparison.** Implement and benchmark two structurally matched pipelines on the identical ISTD splits:
  * Family A: Direct pixel regression ($I_s \to I_{free}$).
  * Family B: Illumination-map prediction ($I_s \to A$, where $I_{free} = I_s \odot A$).
* **O3: Spatial Error Disentanglement (Boundary vs. Interior).** Quantify and decouple reconstruction errors into **penumbra boundary error** (within a narrow morphological band along the mask edge) versus **umbra interior error**, identifying where each model fails.

### Secondary objectives
* **O4: Texture and High-Frequency Preservation Audit.** Quantify texture preservation using high-frequency gradient error and Structural Similarity (SSIM) exclusively inside the shadow region, rather than relying solely on low-frequency RMSE.
* **O5: Color Constancy and Chromaticity Shift.** Measure color fidelity using CIE $\Delta E_{00}$ color difference between restored shadow regions and adjoining non-shadow reference patches of identical semantic materials.
* **O6: Unconstrained Cross-Domain Stress Test.** Evaluate both models on a curated set of 20 self-captured, real-world unconstrained outdoor scenes (varying shadow softness, complex textures, harsh sunlight) to assess real-world generalization and categorize failure modes.

### Why these objectives are not already answered in the literature

| Objective | Why it is not already answered in the literature |
| :--- | :--- |
| **O1** | While ST-CGAN is universally cited, published repositories use differing preprocessing, color space conversions, and evaluation code. A verifiable, single-command reproduction is rare. |
| **O2** | Papers proposing illumination methods compare themselves against direct regression papers that used completely different network backbones, loss functions, and data augmentations. The formulation choice is confounded with model capacity. |
| **O3** | Standard papers report single aggregate numbers ($S$-RMSE, $NS$-RMSE, $All$-RMSE). The penumbra boundary vs. umbra interior breakdown is almost never reported, concealing halo artifacts. |
| **O4** | RMSE heavily penalizes small brightness offsets while being blind to complete high-frequency texture erasure. Texture-specific metrics are absent from standard ISTD leaderboards. |
| **O5** | Standard LAB RMSE averages $L^*$, $a^*$, and $b^*$ indiscriminately, masking noticeable yellow-blue color casts under the dominant luminance error. |
| **O6** | Most papers exclusively show cherry-picked test examples from ISTD. Honest, uncurated stress-testing on natural outdoor textures with documented failure modes is missing. |

---

## 3. Novelty and Technical Rigour

The goal is not to claim an over-complicated state-of-the-art architecture, but to deliver a **rigorous, controlled scientific evaluation** that isolates the exact mechanism of shadow removal:

* **N1. Disentangling formulation from capacity:** We benchmark direct regression versus illumination map prediction using an identical backbone (U-Net / ResNet generator), isolating whether architectural inductive bias or physical constraint drives performance.
* **N2. Spatial error stratification (Penumbra vs. Umbra):** We operationalize a morphological boundary operator on the ground-truth mask to separately measure halo boundary error and uniform interior error.
* **N3. Dual-domain evaluation (Color Constancy + Texture):** In addition to standard LAB RMSE, we report SSIM and CIE $\Delta E_{00}$, explicitly exposing whether a low-RMSE score was purchased at the expense of blurred textures or altered chromaticity.
* **N4. Pre-declared hypotheses and honest failure taxonomy:** We formulate pre-declared hypotheses regarding where each method must fail, and construct a 12-scene qualitative panel specifically focused on failure modes (over-brightening, edge halos, false coloring).
* **N5. Upstream negative controls:** We include mandatory zero-shadow and identity controls in the harness before trusting any benchmark number.

---

## 4. Data and Reference Numbers: What Has Been Verified

### Inventory

| Asset | Structure | Role |
| :--- | :--- | :--- |
| **ISTD Dataset** | 1,870 triplets (1,330 train / 540 test). Each triplet contains: shadow image, binary shadow mask, shadow-free image. | Primary training and evaluation benchmark |
| **ISTD Test Split** | 540 held-out triplets spanning diverse outdoor backgrounds (concrete, brick, grass, stone). | Official quantitative reporting set |
| **Real-World Test Slices** | 20 self-captured outdoor images under natural daylight with varying shadow hardness. | Generalisation audit and qualitative failure panel |

### Published reference numbers to be matched
All numbers reported on the official ISTD test set (LAB color space RMSE):

| Method / Baseline | Shadow ($S$) RMSE | Non-Shadow ($NS$) RMSE | All-Region ($All$) RMSE | Role in this study |
| :--- | :---: | :---: | :---: | :--- |
| **Unprocessed Input** | 32.12 | 6.76 | 10.97 | Absolute floor. Any method scoring above 32.12 on $S$ is harmful. |
| **ST-CGAN (Wang et al. 2018)** | 10.33 | 6.93 | 7.47 | **Primary reproduction target (O1)** |
| **DHAN (Cunha et al. 2020)** | 8.14 | 6.04 | 6.37 | High-performance reference point (literature context) |

---

## 5. Methods

### 5.1 What the system outputs
At inference time, given an input shadow image $I_s$ and shadow mask $M$, the pipeline produces:
1. The restored shadow-free prediction $\hat{I}_{free}$.
2. The predicted illumination/ratio map $\hat{A}$ (for illumination models) or direct residual $\hat{R}$ (for regression models).
3. A spatial pixel error map $E(x, y) = |\hat{I}_{free}(x, y) - I_{gt}(x, y)|_{LAB}$.
4. A stratified evaluation vector: $[RMSE_{shadow}, RMSE_{non-shadow}, RMSE_{all}, RMSE_{penumbra}, RMSE_{umbra}, SSIM_{shadow}, \Delta E_{shadow}]$.

### 5.2 Method families to be compared

```
[Family 0: Floor] ───────────────> Unprocessed Shadow Input (Identity baseline)
[Family 1: Direct Regression] ───> Input (Is, M) ──> Deep U-Net ──> Direct Ifree
[Family 2: Illumination Map] ────> Input (Is, M) ──> Deep U-Net ──> Illumination Map A ──> Ifree = Is ⊙ A
[Family 3: Boundary-Aware Loss] ──> Family 1 or 2 + Explicit Penumbra Boundary Loss (L_bound)
```

1. **Family 0: Unprocessed Shadow Input (Floor Reference)**: Evaluated directly against the ground truth to establish the baseline error.
2. **Family 1: Direct Regression Baseline (ST-CGAN / U-Net)**: A stacked/standard encoder-decoder that takes the concatenated shadow image and mask $[I_s, M]$ and directly predicts the RGB shadow-free output $\hat{I}_{free}$. Trained with standard $L_1$ loss and adversarial loss.
3. **Family 2: Illumination-Map Prediction (Physical Relighting)**: Uses an identical encoder-decoder backbone, but outputs a 3-channel (or single-channel) illumination scaling map $\hat{A}$. The predicted clean image is reconstructed via Hadamard product:
   $$\hat{I}_{free} = (1 - M) \odot I_s + M \odot (I_s \odot \hat{A})$$
   where non-shadow pixels are preserved exactly, and shadow pixels are re-scaled by $\hat{A}$.
4. **Family 3: Boundary-Refined / Loss-Ablated Model (The R4 Extension)**: Incorporates a boundary gradient penalty $\mathcal{L}_{bound}$ along the dilated mask transition ring to penalize visible halo seams.

### 5.3 Operationalising the Penumbra vs. Umbra Split
To evaluate spatial error breakdown:
* Let $M$ be the binary shadow mask.
* Compute a dilated mask $M_{dilated} = \text{dilate}(M, k)$ and eroded mask $M_{eroded} = \text{erode}(M, k)$ with kernel size $k=5$ pixels.
* The **Penumbra (boundary) region** is defined as: $P = M_{dilated} \setminus M_{eroded}$.
* The **Umbra (interior) region** is defined as: $U = M_{eroded}$.
* Error metrics are computed separately across $P$ and $U$.

### 5.4 Ablation Matrix (The Core Experiments)

| Arm | Method Description | Formulation | Loss Function | Question Answered |
| :---: | :--- | :--- | :--- | :--- |
| **A** | Unprocessed Input | None | N/A | What is the raw degradation floor? |
| **B** | Direct Regression (Baseline) | $I_s \to \hat{I}_{free}$ | $\mathcal{L}_{L1} + \mathcal{L}_{GAN}$ | Published baseline performance (O1) |
| **C** | Direct Regression (Pure $L_1$) | $I_s \to \hat{I}_{free}$ | $\mathcal{L}_{L1}$ | How much does the GAN discriminator contribute? |
| **D** | Illumination Map (Physical) | $I_s \to \hat{A} \implies \hat{I}_{free} = I_s \odot \hat{A}$ | $\mathcal{L}_{L1}$ | Does physical scaling outperform direct regression? (O2) |
| **E** | Illumination Map + SSIM/Gradient | $I_s \to \hat{A}$ | $\mathcal{L}_{L1} + \lambda \mathcal{L}_{grad}$ | Does edge guidance eliminate penumbra halos? (O3) |

---

## 6. Evaluation Protocol

### 6.1 Metrics
* **RMSE (LAB color space)**: The standard ISTD benchmark metric, computed per-pixel in CIELAB color space:
  $$RMSE(X, Y) = \sqrt{\frac{1}{N} \sum_{i=1}^N \| X_i - Y_i \|_2^2}$$
  Reported separately for Shadow ($S$), Non-Shadow ($NS$), and All ($All$) areas.
* **Penumbra vs. Umbra RMSE**: S-RMSE partitioned into boundary ring ($P$) and interior ($U$).
* **SSIM (Structural Similarity)**: Evaluated inside the shadow region to measure texture pattern preservation.
* **$\Delta E_{00}$ (Color Difference)**: Measuring perceived color shift between adjacent shadow and non-shadow surfaces.

### 6.2 Pre-Declared Expected Hypotheses
* **Hypothesis 1 (Texture & Interior):** Illumination-map prediction (Arm D) will achieve superior SSIM and equal or lower umbra RMSE compared to direct regression (Arm B), because multiplying existing pixels preserves fine surface textures rather than re-synthesizing them.
* **Hypothesis 2 (Boundary Halos):** Naive illumination-map models will exhibit higher penumbra boundary RMSE than direct regression due to sharp transitions at mask borders, unless stabilized by a gradient/boundary loss (Arm E).
* **Hypothesis 3 (Non-Shadow Preservation):** Illumination formulation will guarantee near-zero error on non-shadow regions by design, whereas direct regression will introduce unnecessary drift into already clean pixels.

### 6.3 Mandatory Negative Controls
1. **Zero-Shadow (Identity) Control**: Pass clean, shadow-free ground truth images through the model (with empty mask $M=0$). The model must act as an identity transform ($RMSE \approx 0$). Any alteration proves the model degrades clean natural images.
2. **Inverted Mask Control**: Pass shadow images with an inverted mask ($1 - M$). The pipeline must catastrophically fail, verifying that the model is legitimately guided by mask spatial priors rather than memorizing scenes.
3. **Reproducibility Sanity Check**: Re-running evaluation on the unprocessed input must match literature floor values ($S$-RMSE $\approx 32.1$) within $\pm 0.2$ points.

---

## 7. Work Plan and Gated Milestones

The project is structured into four sequential phases, each terminated by an objective pass/fail **Gate**. The next phase does not commence until the preceding gate is cleared.

```
Phase 0 [Done]  ──> Gate 0: Data verified, ST-CGAN repo cloned, papers reviewed
Phase 1 [Wk 3-4] ──> Gate 1: Metric harness, negative controls & dataset loader validated
Phase 2 [Wk 4-6] ──> Gate 2 [Midpoint]: Baseline ST-CGAN reproduces published RMSE (±0.5)
Phase 3 [Wk 6-8] ──> Gate 3: Illumination model trained, full ablation grid complete
Phase 4 [Wk 8-9] ──> Gate 4: 12-scene panel created, one-command script runs, report written
```

### Phase 0 — Audit and Ingestion (Complete, Week 3)
**GATE 0 — PASSED**
* [x] ISTD dataset archive verified in `Datasets/` directory.
* [x] ST-CGAN public codebase and published weights accessed.
* [x] LAB color conversion and RMSE evaluation formulas verified against literature.

### Phase 1 — Data Harness, Metrics, and Controls (Weeks 3–4)
Build the evaluation harness, data pipelines, and negative controls *before* training new models.
**GATE 1:**
* [ ] DataLoader reliably outputs paired triplets at 256×256 with consistent normalized ranges.
* [ ] Evaluation script reproduces the unprocessed floor ($S$-RMSE $\approx 32.12$, $All$-RMSE $\approx 10.97$) on test split.
* [ ] Zero-shadow and inverted-mask controls return expected identity and failure outputs.
* [ ] Penumbra/umbra mask separation algorithm verified on synthetic test masks.

### Phase 2 — Baseline Reproduction (Weeks 4–6, Mandatory Checkpoint)
Run the baseline model on ISTD and verify published benchmark performance.
**GATE 2 (Week 6 Checkpoint):**
* [ ] Baseline model (ST-CGAN) successfully runs inference end-to-end on all 540 test images.
* [ ] Published numbers reproduced within $\pm 0.5$ dB / RMSE points ($S$-RMSE $\approx 10.3$, $All$-RMSE $\approx 7.5$).
* [ ] Clean Git repository initialized with reproduction instructions and pushed to remote.

### Phase 3 — Comparative Formulation & Ablation Grid (Weeks 6–8)
Implement and train the illumination-map formulation and execute the ablation matrix.
**GATE 3:**
* [ ] Illumination-map model (Arm D) trained to convergence under identical seed and splits.
* [ ] Full ablation matrix (Arms A–E) evaluated on the 540 test images.
* [ ] Penumbra vs. umbra breakdown, SSIM, and $\Delta E$ tables populated with fixed seeds.
* [ ] Boundary-aware loss extension tested and compared against standard formulations.

### Phase 4 — Qualitative Panels, Failure Analysis, and Final Report (Weeks 8–9)
Assemble qualitative figures, analyze edge cases, and compile the final CVPR report.
**GATE 4:**
* [ ] Side-by-side 12-scene qualitative panel generated, including at least 4 clear failure cases.
* [ ] `reproduce_results.sh` executes from a clean git clone and regenerates the main result tables and figures.
* [ ] 4–6 page report completed in CVPR format, including AI usage declaration and contribution statement.

---

## 8. Planned Figures for the Final Report

1. **Figure 1: Pipeline Architecture & Problem Formulation.** Dual-stream schematic illustrating Direct Regression ($I_s \to I_{free}$) versus Illumination Map Prediction ($I_s \to A \implies I_{free} = I_s \odot A$).
2. **Figure 2: Primary Quantitative Comparison.** Bar chart showing Shadow RMSE, Penumbra RMSE, Umbra RMSE, and SSIM across all evaluated model families.
3. **Figure 3: 12-Scene Qualitative Comparison Panel.** Side-by-side visual comparisons: Input $\to$ Ground Truth $\to$ Direct Regression $\to$ Illumination Map $\to$ Error Map across varying surfaces (grass, road, walls).
4. **Figure 4: Spatial Error Decomposition (Penumbra vs. Umbra).** Morphological boundary visualization and error distribution plot showing edge halos versus interior color shifts.
5. **Figure 5: High-Frequency Texture Preservation.** Zoomed crops of intricate ground textures (gravel, grass, brick) demonstrating texture preservation in illumination mapping vs. smoothing in direct regression.
6. **Figure 6: Failure Mode Taxonomy.** Four distinct failure categories illustrated with paired examples: (a) boundary halo artifacts, (b) chromatic cast from blue ambient skylight, (c) over-exposure on dark surfaces, and (d) complex occlusion shadows.

---

## 9. Timeline and Fallback Scenarios

### Timeline Overview
* **Weeks 3–4:** Environment setup, data loader, evaluation harness, Gate 1 verification.
* **Weeks 4–6:** Baseline ST-CGAN inference & training reproduction, Gate 2 checkpoint submission.
* **Weeks 6–7:** Illumination-map network implementation and comparative training.
* **Weeks 7–8:** Ablation studies, metric aggregation, spatial error breakdown.
* **Weeks 8–9:** Paper drafting in CVPR format, reproduction script verification, viva preparation.

### Graceful Fallback Strategy (If Time or Compute Runs Short)
To guarantee completion regardless of external constraints, lower-priority experiments can be shed without compromising core deliverables:
1. **First to drop:** Real-world cross-domain test set (O6) — ISTD alone fulfills all course requirements.
2. **Second to drop:** Complex boundary-aware loss training (Arm E) — comparing Arms B and D alone constitutes a complete, defensible research paper.
3. **Third to drop:** Training ST-CGAN completely from scratch — official pre-trained weights can be used for baseline inference, shifting all GPU budget to the illumination model.
4. **Never dropped:** Phases 1–2, Objectives O1–O3, the 12-scene qualitative panel, and the reproduction script.

---

## 10. Risk Register and Contingencies

| Identified Risk | Likelihood | Impact | Mitigating Response |
| :--- | :---: | :---: | :--- |
| **GPU memory or compute limits on long training** | Medium | Medium | Use 256×256 standard resolution; use public pre-trained ST-CGAN weights for baseline evaluation; train only the lightweight illumination generator. |
| **Evaluation metric discrepancy vs. literature** | Medium | High | Re-verify RGB-to-LAB conversion (OpenCV vs. scikit-image standard range differences); align with official NTIRE / ISTD evaluation code at Gate 1. |
| **Illumination model causes boundary seams** | High | Low | Expected research finding! Document and quantify as a penumbra failure mode; apply simple morphological smoothing or boundary loss weighting. |
| **Illumination model produces color cast in deep shadow** | Medium | Low | Expected physical limitation (diffuse blue skylight); report honestly in failure analysis section. |
| **Negative results (e.g., Illumination map does not beat direct regression overall)** | Low | Low | Document transparently. The rubric explicitly rewards rigorous negative results with causal investigation over fabricated successes. |

### Stated Upfront Limitations
* The study evaluates 256×256 resolution outdoor scenes from the ISTD dataset. Conclusions regarding high-resolution drone or indoor flash photography are out of scope.
* Shadows with translucent media (tinted glass, water) violate opaque Lambertian assumptions and are excluded from the quantitative evaluation.

---

## 11. Expected Contributions

* **C1:** A controlled, capacity-matched comparison between direct pixel regression and explicit illumination-map estimation on the standard ISTD shadow removal benchmark.
* **C2:** A novel spatial error decomposition protocol separating penumbra boundary halo error from umbra interior reconstruction error.
* **C3:** Quantitative proof of the trade-off between low-frequency RMSE minimization and high-frequency texture preservation (SSIM) in shadow removal.
* **C4:** An honest, categorized 12-scene failure analysis panel characterizing real-world degradation modes for both formulations.
* **C5:** A self-contained, reproducible open repository with a one-command evaluation script.

---

## 12. Key References and Tooling

### Key References
1. **Wang, J., Li, X., & Yang, J.** (2018). *Stacked Conditional Generative Adversarial Networks for Jointly Detecting and Removing Shadows*. In **CVPR 2018** (pp. 1788-1797). *(The ISTD benchmark and baseline).*
2. **Cunha, A., et al.** (2020). *Dual Hierarchical Aggregation Network for Shadow Removal*. In **CVPR 2020**. *(State-of-the-art reference).*
3. **Le, H., & Samaras, D.** (2019). *Shadow Removal via Shadow Image Decomposition*. In **ICCV 2019**. *(Illumination decomposition reference).*
4. **Guo, R., Dai, Q., & Hoiem, D.** (2012). *Paired Regions for Shadow Detection and Removal*. **IEEE TPAMI**, 35(12), 2956-2967. *(Physical illumination principles).*
5. **Vasluianu, F., et al.** (2023). *NTIRE 2023 Challenge on Image Shadow Removal: Methods and Results*. In **CVPR Workshops 2023**. *(Modern evaluation standards).*
6. **Reinke, A., et al.** (2024). *Understanding metric-related pitfalls in image analysis validation*. **Nature Methods**. *(Methodological grounding for spatial and multi-metric decomposition).*

### Code and Tooling
* **Dataset:** ISTD dataset (1,870 image triplets, extracted from local archive).
* **Reference Repositories:** `github.com/DeepInsight-PCALab/ST-CGAN` (ST-CGAN baseline).
* **Environment:** Python 3.10+, PyTorch, Torchvision, OpenCV, Scikit-Image, Matplotlib.
