# Scaling Laws & GQA Ablation Study

![Model Sizes](https://img.shields.io/badge/Model%20Sizes-3M%20to%2020M-blue)
![Hardware](https://img.shields.io/badge/Hardware-Apple%20M2%20Air%20(MPS)-orange)
![Python](https://img.shields.io/badge/Python-3.x-green)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red)

## What This Is

This project is an independent Machine Learning scaling law study comparing standard Multi-Head Attention (MHA) against Grouped Query Attention (GQA) across eight small transformer models trained from scratch on exactly 200M tokens. By locking all external variables—such as the dataset, context window, and learning rate schedule—the experiment tests whether the "free lunch" of GQA (deleting memory heads and reallocating their parameters to the reasoning engine) holds true across different model scales while simultaneously validating predictable architectural scaling.

The headline result is a statistically perfect 0.99999 normalized validation loss curve correlation between MHA and GQA models at identical parameter scales, proving that iso-parameter scaling flawlessly preserves a model's optimization trajectory (Section 4.2). Furthermore, the experiment confirmed strict power-law scaling across both architectures, demonstrating predictable exponent-driven loss decay as model parameter counts expanded.

## Research Questions

* **Objective A: Proving the Scaling Law.** I wanted to mathematically prove that as a neural network gets wider (more parameters), its fundamental understanding of language improves in a predictable, exponential curve, even if it reads the exact same amount of data.
  * *Answer:* Validation loss predictably decayed following a strict power-law exponent as model capacity scaled up, absorbing an identical learning rate schedule without instability (Section 4.1).
* **Objective B: The GQA "Free Lunch" Hypothesis.** The industry hypothesis is that if you take deleted memory parameters and inject them into the model's reasoning engine (the Feed-Forward Network), the model will perform just as well while running much faster.
  * *Answer:* GQA maintained exact performance parity via iso-parameter scaling (Section 4.2). On Apple MPS, GQA decoding first looked 23-29% slower than MHA. That came from the inference code copying the K/V cache every step. With the copy removed, GQA decodes about as fast as MHA at 5M and 25-28% faster at 10M and 20M. The 3M GQA model is still about 2x slower than 3M MHA. The cause is not found (see Key Finding 5).

## Experimental Setup

### Table 1: Controlled Variables
| Tokens | Layers | Context | Vocab | LR Peak | LR Schedule |
|---|---|---|---|---|---|
| 200,000,000 | 8 | 256 | 8192 | 0.00030 | Cosine decay to 0.000030 |

### Table 2: All 8 Models
| Run | Params | Type | n_heads | n_kv_heads | ffn_dim | Val_Loss | Perplexity |
|---|---|---|---|---|---|---|---|
| RUN_1(3M) | 2.75M | MHA | 4 | 4 | 384 | 2.1334 | 8.44 |
| RUN_3(5M) | 5.12M | MHA | 6 | 6 | 512 | 1.9885 | 7.30 |
| RUN_4(10M) | 10.10M | MHA | 8 | 8 | 960 | 1.8605 | 6.43 |
| RUN_2(20M) | 19.67M | MHA | 12 | 12 | 1280 | 1.7673 | 5.86 |
| RUN_8(3M_GQA) | 2.75M | GQA | 4 | 1 | 448 | 2.1291 | 8.41 |
| RUN_6(5M_GQA) | 5.12M | GQA | 6 | 3 | 576 | 1.9886 | 7.31 |
| RUN_5(10M_GQA) | 10.10M | GQA | 8 | 2 | 1088 | 1.8594 | 6.42 |
| RUN_7(20M_GQA) | 19.67M | GQA | 12 | 3 | 1472 | 1.7736 | 5.89 |

## Key Findings

### 1. Scaling Law Confirmation
Validation loss predictably decayed following a strict power-law curve yielding exponents of -0.096 for MHA and -0.093 for GQA. The larger models effortlessly absorbed the identical universal learning rate schedule without instability, effectively scaling optimally (Section 4.1).

### 2. GQA Iso-Parameter Parity
Iso-parameter scaling flawlessly preserves optimization trajectory. MHA and GQA models at identical scales demonstrated a statistically perfect 0.99999 normalized curve correlation across all four pairs (Section 4.2).

### 3. Curriculum Lock-in and Data Insufficiency
All models experienced severe slope convergence deep into training, flattening to an identical rate of -0.00020 to -0.00060 per 1000 steps. This proves optimization was definitively bottlenecked by the 200M token dataset's inherent difficulty rather than parameter capacity (Section 4.3).

### 4. Hardware Throughput
Training throughput showed non-monotonic results for GQA: slower at 3M and 20M, faster at 5M and 10M (Section 4.4). The training `model.py` uses the same expand-and-reshape code as the old inference path, so the K/V copy is a likely cause here too. I did not re-run training with the fix, so this is untested. The AMX tiling explanation (`ffn_dim` not a multiple of 128) is also untested, and no CUDA run has been done.

| Model | Type | Params | Mean tok/sec |
|---|---|---|---|
| RUN_1(3M) | MHA | 2.75M | 18610 tok/sec (Apple M2 Air, MPS backend) |
| RUN_3(5M) | MHA | 5.12M | 12158 tok/sec (Apple M2 Air, MPS backend) |
| RUN_4(10M) | MHA | 10.10M | 8208 tok/sec (Apple M2 Air, MPS backend) |
| RUN_2(20M) | MHA | 19.67M | 5085 tok/sec (Apple M2 Air, MPS backend) |
| RUN_8(3M_GQA) | GQA (4:1) | 2.75M | 17657 tok/sec (Apple M2 Air, MPS backend) |
| RUN_6(5M_GQA) | GQA (2:1) | 5.12M | 12563 tok/sec (Apple M2 Air, MPS backend) |
| RUN_5(10M_GQA) | GQA (4:1) | 10.10M | 8508 tok/sec (Apple M2 Air, MPS backend) |
| RUN_7(20M_GQA) | GQA (4:1) | 19.67M | 4708 tok/sec (Apple M2 Air, MPS backend) |

### 5. Inference Benchmarks
**GQA was slower in the first benchmark because of the inference code, not because of GQA.** The first benchmark showed every GQA model 23-29% slower than its MHA twin (for example 20M: 111.21 MHA vs 85.28 GQA tok/s). 

*Cause.* `inference.py` expanded the cached K/V from `n_kv_heads` to `n_heads` in every layer at every decode step (`expand(...).reshape(...)`, then `.contiguous()`). For GQA, `reshape` of an expanded tensor makes a copy, so each step wrote out a full MHA-sized K and V and ran extra copy ops. MHA has nothing to expand, so it skipped all of this. The KV cache itself was already stored at `n_kv_heads`.

*Fix.* The query heads that share a KV head are folded into the sequence axis instead: `q` goes from `(B, n_heads, T, d)` to `(B, n_kv_heads, h_factor*T, d)`, and K/V are read from the cache as they are. Decoding (T = 1) needs no mask. Prefill uses a causal mask repeated once per group. Weights and outputs do not change. The old path is still available with `--attn legacy`. A second variant, `--attn sdpa_gqa` (`enable_gqa=True` in SDPA), ran at the same speed within noise. `fold` is the default because it does not depend on SDPA's GQA support.

*Correctness.* For all 8 models (final checkpoints, step 24413), `fold` and `sdpa_gqa` produce the same 200 greedy tokens as `legacy`. The maximum absolute difference in the prompt logits is 0.0 in both bf16 autocast and fp32. In the 200 decode steps the largest logit difference is 0.0625 (bf16, 10M and 20M GQA with `fold`) and 0.0 elsewhere, without changing any token.

*Method.* Apple M2 Air, 16 GB, MPS, PyTorch 2.9.1. Prompt: `"First Citizen:\nBefore we proceed any further, hear me speak."` (17 tokens), 200 new tokens, greedy, bf16 autocast, as in `inference.py`. Per model: 2 warmup runs, then 10 timed runs per variant, with the variants interleaved run by run. `torch.mps.synchronize()` runs before and after the timer. Speed is 199 tokens divided by the time of the decode loop, including `.item()` and detokenisation per token. Reproduce with `benchmark_inference.py` (below). The prompt and run count of the first benchmark were not recorded, so its absolute numbers are not comparable with these. Other apps were running during the benchmark, which explains the large spread on some models (std up to 29 tok/s).

| Model | Type | Legacy tok/s (mean ± std) | Fixed tok/s (mean ± std) | Change |
|---|---|---|---|---|
| RUN_1(3M) | MHA | 232.99 ± 14.88 | 229.39 ± 18.66 | -1.5% |
| RUN_3(5M) | MHA | 196.03 ± 12.83 | 207.30 ± 4.24 | +5.7% |
| RUN_4(10M) | MHA | 163.56 ± 24.00 | 157.57 ± 29.31 | -3.7% |
| RUN_2(20M) | MHA | 121.30 ± 20.04 | 123.78 ± 20.79 | +2.0% |
| RUN_8(3M_GQA) | GQA (4:1) | 115.71 ± 12.58 | 114.85 ± 16.69 | -0.7% |
| RUN_6(5M_GQA) | GQA (2:1) | 128.63 ± 2.71 | 201.84 ± 11.62 | +56.9% |
| RUN_5(10M_GQA) | GQA (4:1) | 118.78 ± 9.27 | 197.21 ± 7.83 | +66.0% |
| RUN_7(20M_GQA) | GQA (4:1) | 92.16 ± 10.16 | 158.63 ± 11.75 | +72.1% |

MHA changes are within noise, as expected: the MHA path has no copy to remove. GQA speed relative to MHA at the same size (mean tok/s):

| Size | GQA vs MHA, legacy | GQA vs MHA, fixed |
|---|---|---|
| 3M | -50.3% | -49.9% |
| 5M | -34.4% | -2.6% |
| 10M | -27.4% | +25.2% |
| 20M | -24.0% | +28.2% |

The 10M and 20M MHA runs were the noisiest (see min/max below). Using medians, the fixed gaps are +19.9% (10M) and +30.4% (20M), and the legacy gaps are -26.3% and -24.1%.

<details>
<summary>Full statistics (tok/s)</summary>

| Model | Variant | Mean | Std | Min | Max | Median |
|---|---|---|---|---|---|---|
| RUN_1(3M) | legacy | 232.99 | 14.88 | 191.39 | 241.46 | 237.44 |
| RUN_1(3M) | fold | 229.39 | 18.66 | 195.16 | 247.06 | 236.48 |
| RUN_3(5M) | legacy | 196.03 | 12.83 | 171.33 | 206.46 | 201.37 |
| RUN_3(5M) | fold | 207.30 | 4.24 | 202.14 | 214.12 | 206.72 |
| RUN_4(10M) | legacy | 163.56 | 24.00 | 115.56 | 190.57 | 167.29 |
| RUN_4(10M) | fold | 157.57 | 29.31 | 109.55 | 188.68 | 166.43 |
| RUN_2(20M) | legacy | 121.30 | 20.04 | 81.61 | 141.07 | 125.83 |
| RUN_2(20M) | fold | 123.78 | 20.79 | 81.82 | 151.60 | 122.42 |
| RUN_8(3M_GQA) | legacy | 115.71 | 12.58 | 93.17 | 129.90 | 116.60 |
| RUN_8(3M_GQA) | fold | 114.85 | 16.69 | 88.73 | 132.34 | 119.94 |
| RUN_6(5M_GQA) | legacy | 128.63 | 2.71 | 122.59 | 131.45 | 128.86 |
| RUN_6(5M_GQA) | fold | 201.84 | 11.62 | 175.57 | 212.83 | 205.05 |
| RUN_5(10M_GQA) | legacy | 118.78 | 9.27 | 98.47 | 127.01 | 123.21 |
| RUN_5(10M_GQA) | fold | 197.21 | 7.83 | 181.45 | 207.64 | 199.48 |
| RUN_7(20M_GQA) | legacy | 92.16 | 10.16 | 70.76 | 103.52 | 95.46 |
| RUN_7(20M_GQA) | fold | 158.63 | 11.75 | 136.21 | 172.76 | 159.66 |

</details>

**What is still open.** The 3M GQA model (`n_kv_heads = 1`, `ffn_dim = 448`) is about 2x slower than the 3M MHA model both before and after the fix. So its slowdown does not come from the K/V copy. Timing single layers on this machine showed both the attention block and the MLP of the 3M GQA model taking longer than those of the 3M MHA model. That fits the earlier guess that `ffn_dim = 448` suits the matrix kernels badly, but this was not isolated. At these sizes decoding is probably limited by per-op overhead more than by memory bandwidth (not measured), so GQA's smaller KV cache has little to save at a 256-token context. No longer-context run was done.

## Visualizations

![Loss vs Tokens](Visualizations/1_Loss_vs_Tokens.png)
**Graph 1: Validation Loss vs Tokens Seen.** Shows the validation loss monotonically decreasing over the 200M token dataset. Look for the tight clustering between the MHA and GQA pairs at each parameter scale.

![Loss vs FLOPs](Visualizations/2_Loss_vs_FLOPs.png)
**Graph 2: Scaling Law Loss vs Compute.** Displays validation loss mapped against raw floating-point operations. Look for the linear trend downward on this log-log scale, confirming predictable efficiency.

![Pareto Frontier](Visualizations/3_Loss_vs_Model_Size.png)
**Graph 3: Pareto Frontier Model Size vs Loss.** Compares final validation loss against parameter counts alongside power-law best fits. Look for the overlapping MHA and GQA trend lines and identical exponents.

![Perplexity Comparison](Visualizations/4_Perplexity_Comparison.png)
**Graph 4: Perplexity Comparison.** Presents the final language fluency scores for all eight models. Look for the consistent reduction in perplexity as model capacity increases from 3M to 20M.

![Hardware Throughput](Visualizations/5_Hardware_Throughput.png)
**Graph 5: Hardware Efficiency Tokens/Sec.** Details the training throughput speeds on Apple Silicon. Look for the non-monotonic scaling of GQA ablations, specifically the deceleration of 3M and 20M models compared to their MHA peers.

![Throughput Boxplots](Visualizations/6_Throughput_Boxplots.png)
**Graph 6: Throughput Distribution Boxplots.** Contrasts the variance in training speed between MHA and GQA architectures. Look for the severely expanded variance in 3M and 20M GQA models, indicating unoptimized kernel tiling.

![Rolling Loss Gap](Visualizations/7_Rolling_Loss_Gap.png)
**Graph 7: Rolling Average Loss Gap.** Compares raw validation loss against a 10-step rolling average of training loss with standard deviation variance. Look for how the rolling training loss accurately situates below validation loss despite high step-to-step noise.

![Execution Spike](Visualizations/8_RUN4_Execution_Spike.png)
**Graph 8: Execution Time Spike (RUN 4).** Zoomed in analysis of execution time against validation loss between steps 16000 and 20000. Look for the massive 8866ms hardware spike having zero impact on the validation loss trajectory.

## Running Inference

First download the model weights from the Releases unzip it then put the desired model .pt in its respective checkpoints folder

```python
# Change this one line to switch between all 8 models
MODEL_PATH = "RUN_1(3M)/checkpoints/3_MHA.pt"

python inference.py --prompt "your text here" --max_tokens 200
```
Pick the attention variant with `--attn fold` (default), `sdpa_gqa` or `legacy`; all give the same tokens. Use `--ckpt` to pass a checkpoint path. MPS activates automatically on Apple Silicon. Nothing here has been run on CUDA.

## Reproducing the Inference Benchmark

`benchmark_inference.py` checks that the variants agree (tokens and logits) and then times them. Weights are not part of the repo; `--ckpt_root` points to a folder that holds `RUN_*/checkpoints/gpt_ckpt_step_24413.pt`. It only reads from that folder. The raw numbers behind the tables above are in `results/inference_benchmark_m2_air.json`.

```bash
python benchmark_inference.py --ckpt_root /path/to/weights --attn legacy fold sdpa_gqa --runs 10 --warmup 2 --out results.json

# longer generation, one model pair (quality past the 256-token training context is not meaningful, only speed)
python benchmark_inference.py --ckpt_root /path/to/weights --models "RUN_2(20M)" "RUN_7(20M_GQA)" \
    --attn legacy fold --long_context 1536 --no_detok --skip_check
```

## Limitations

* Identical LR schedule across scales: deliberate isolation choice, implications discussed in Section 4.1
* 200M token budget: slope convergence evidence in Section 4.3 suggests larger models are underutilised
* All throughput numbers are MPS-specific and from one machine (M2 Air, other apps running). Training throughput was not re-measured after the attention finding in Key Finding 5
* Inference was timed at a short context (about 217 tokens). The longer-context case, where GQA's smaller KV cache should matter more, was not measured

## Future Work

* Find why the 3M GQA model is about 2x slower than 3M MHA (profile its attention and MLP; test `ffn_dim` rounded to a multiple of 128)
* Re-run training throughput with the folded attention to see how much of the training slowdown was the K/V copy
* Measure inference at longer contexts (1k+ tokens), where the KV cache is larger
* Run identical experiment on CUDA to validate 13% FLOP reduction produces real wall-clock speedup
* Extend token budget past 200M to test whether slope convergence persists or larger models diverge
* Investigate the 8866ms system freeze symptom in RUN_4 at step 18000 using OS-level telemetry to determine if it was a thermal throttle or an I/O swap block

## Citation

```bibtex
@misc{gqa_scaling_2026,
  title={Scaling Laws and Grouped Query Attention: An Ablation Study on Apple Silicon},
  author={Shudhanshu Ranjan},
  year={2026},
  url={https://github.com/shudhanshuman/LLaMA}
}
```
