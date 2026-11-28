# Training Notes — P03 Shadow Removal

> **Important:** Checkpoints are NOT stored in this repo (they exceed the 100 MB GitHub limit).
> Download them from the Google Drive link in the README.
> `bash run_all.sh` performs **inference only** using the saved checkpoints — no retraining required.

---

## Training Configuration

| Setting | Arm B (Direct Reg.) | Arm D (Illum. Map) | Arm E (Illum. Map + L_bound) |
|:---|:---:|:---:|:---:|
| Architecture | UNetDirect | UNetIllum | UNetIllum |
| Input | [shadow_RGB, mask] 4ch | [shadow_RGB, mask] 4ch | [shadow_RGB, mask] 4ch |
| Output | Shadow-free RGB | Illumination map A | Illumination map A |
| Epochs | 50 | 50 | 50 |
| Batch size | 8 | 8 | 8 |
| Image size | 256×256 | 256×256 | 256×256 |
| Optimizer | Adam | Adam | Adam |
| Learning rate | 1e-4 | 1e-4 | 1e-4 |
| Loss | Pixel L1 (shadow region) | Pixel L1 (shadow region) | Pixel L1 + λ·L_bound (λ=0.1) |
| **Seed** | **42** | **42** | **42** |
| Hardware | RTX 5060 Laptop GPU | RTX 5060 Laptop GPU | RTX 5060 Laptop GPU |
| Runtime | ~1–2 hrs | ~1–2 hrs | ~1–2 hrs |

---

## Seed Usage

Seed `42` was fixed before training via:
```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
```

The same seed is enforced at inference time by `reproduce_results.py` and is printed to
the console at startup and stored in `results/reproduced_results.json` under the `"seed"` key.

---

## Checkpoint Sizes

| Checkpoint | File | Size |
|:---|:---|:---:|
| Arm B — Direct Regression | `checkpoints/direct_best.pth` | ~51 MB |
| Arm D — Illum. Map (no boundary) | `checkpoints/illum_no_bound/illum_best.pth` | ~153 MB |
| Arm E — Illum. Map + L_bound | `checkpoints/illum_best.pth` | ~153 MB |

All three are available via the Google Drive link in the README.

---

## Why Training Logs Are Not Committed

Training was run interactively in a local session. Per-epoch loss curves and validation
metrics were monitored in real time but not redirected to a file. The final evaluation
metrics — which are the numbers that appear in the report — are fully reproducible from
`bash run_all.sh` using the committed checkpoints, and are stored in:

- `results/reproduced_results.json` — full 540-image benchmark metrics + seed
- `results/ablation_study/ablation_results.json` — 5-arm ablation across Arms A–E
- `results/failure_analysis_metrics.json` — 4 failure mode case metrics
- `results/logs/run_all.log` — representative console output of `bash run_all.sh`

Every number in the report traces to one of these committed JSON files.
