"""Inference benchmark for the 8 MHA / GQA models.

For each model it
  1. checks that the attention variants give the same greedy tokens and nearly the same logits as `legacy`
  2. measures decode speed (tok/s) for each variant, runs interleaved, with warmup

The decode loop matches inference.py: prefill the prompt, then greedy decode one token at a time
under bf16 autocast, with `.item()` on every token and sliding-window detokenisation. Speed is
(max_tokens - 1) / time of the autoregressive phase.

Example:
    python benchmark_inference.py --ckpt_root /path/to/weights --attn legacy fold
    python benchmark_inference.py --ckpt_root /path/to/weights --models "RUN_2(20M)" "RUN_7(20M_GQA)" \\
        --long_context 1536 --attn legacy fold

--ckpt_root holds the RUN_*/checkpoints/ folders. Weights are only read, never written.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from inference import ATTN_IMPLS, load_model, set_attn_impl

MODELS = [
    "RUN_1(3M)", "RUN_3(5M)", "RUN_4(10M)", "RUN_2(20M)",
    "RUN_8(3M_GQA)", "RUN_6(5M_GQA)", "RUN_5(10M_GQA)", "RUN_7(20M_GQA)",
]
DEFAULT_PROMPT = "First Citizen:\nBefore we proceed any further, hear me speak."


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def autocast_for(device):
    return torch.autocast(device_type=device, dtype=torch.bfloat16)


@torch.inference_mode()
def generate(model, device, prompt_ids, max_tokens, tokenizer=None, return_logits=False):
    """Greedy decode like inference.py. Returns (tokens, tok_per_sec, (prompt_logits, decode_step_logits))."""
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    ctx = autocast_for(device)

    with ctx:
        logits = model(ids, start_pos=0)
    prompt_logits = logits.float().cpu() if return_logits else None  # (1, prompt_len, vocab)
    step_logits = []
    nxt = torch.argmax(logits[:, -1, :], dim=-1)
    tokens = [nxt.item()]
    cur, pos = nxt.unsqueeze(1), ids.size(1)
    prev = prompt_ids[-1]

    sync(device)
    t0 = time.time()
    for _ in range(max_tokens - 1):
        with ctx:
            logits = model(cur, start_pos=pos)
        if return_logits:
            step_logits.append(logits[:, -1, :].float().cpu())
        nxt = torch.argmax(logits[:, -1, :], dim=-1)
        tid = nxt.item()
        tokens.append(tid)
        if tokenizer is not None:  # same sliding-window detokenisation as inference.py
            a = tokenizer.decode([prev])
            b = tokenizer.decode([prev, tid])
            _ = b[len(a):]
        cur, pos, prev = nxt.unsqueeze(1), pos + 1, tid
    sync(device)
    dt = time.time() - t0
    return tokens, (max_tokens - 1) / dt, (prompt_logits, torch.cat(step_logits) if return_logits else None)


def stats(xs):
    return dict(mean=statistics.mean(xs), median=statistics.median(xs), std=statistics.stdev(xs) if len(xs) > 1 else 0.0,
                min=min(xs), max=max(xs), n=len(xs))


def find_ckpt(root, name, step):
    p = Path(root) / name / "checkpoints" / f"gpt_ckpt_step_{step}.pt"
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt_root", required=True, help="folder that contains RUN_*/checkpoints/")
    ap.add_argument("--step", type=int, default=24413, help="checkpoint step (final = 24413)")
    ap.add_argument("--models", nargs="+", default=MODELS, help="run folder names")
    ap.add_argument("--attn", nargs="+", default=["legacy", "fold"], choices=ATTN_IMPLS,
                    help="variants to compare; the first one is the reference for the correctness check")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--max_tokens", type=int, default=200)
    ap.add_argument("--runs", type=int, default=10, help="timed runs per variant")
    ap.add_argument("--warmup", type=int, default=2, help="untimed runs per variant")
    ap.add_argument("--long_context", type=int, default=0,
                    help="if set, generate this many tokens instead of --max_tokens (quality past 256 is not meaningful)")
    ap.add_argument("--no_detok", action="store_true", help="skip detokenisation inside the timed loop")
    ap.add_argument("--skip_check", action="store_true")
    ap.add_argument("--out", default=None, help="write results as JSON")
    a = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = Tokenizer.from_file(a.tokenizer)
    prompt_ids = tok.encode(a.prompt).ids
    n_new = a.long_context or a.max_tokens
    detok = None if a.no_detok else tok
    results = {"device": device, "torch": torch.__version__, "prompt_len": len(prompt_ids),
               "max_tokens": n_new, "runs": a.runs, "warmup": a.warmup, "step": a.step, "models": {}}
    print(f"device={device} torch={torch.__version__} prompt_tokens={len(prompt_ids)} "
          f"new_tokens={n_new} runs={a.runs} warmup={a.warmup}")

    for name in a.models:
        ckpt = find_ckpt(a.ckpt_root, name, a.step)
        # Cache and RoPE table are sized for the whole run (RoPE table = 2 x max_seq_len in inference.py).
        model, _ = load_model(str(ckpt), len(prompt_ids) + n_new + 10, a.attn[0])
        rec = {"checkpoint": f"{name}/checkpoints/{ckpt.name}"}

        if not a.skip_check:
            ref_tokens, ref_logits, ref_fp32 = None, None, None
            rec["check"] = {}
            ids = torch.tensor([prompt_ids], device=device)
            for impl in a.attn:
                set_attn_impl(model, impl)
                toks, _, lg = generate(model, device, prompt_ids, a.max_tokens, return_logits=True)
                with torch.inference_mode():  # fp32 prompt logits, no autocast
                    fp32 = model(ids, start_pos=0).float().cpu()
                if ref_tokens is None:
                    ref_tokens, ref_logits, ref_fp32 = toks, lg, fp32
                    continue
                rec["check"][impl] = {
                    "tokens_identical": toks == ref_tokens,
                    "first_mismatch": next((i for i, (x, y) in enumerate(zip(toks, ref_tokens)) if x != y), None),
                    "prompt_logits_max_abs_diff_bf16": (lg[0] - ref_logits[0]).abs().max().item(),
                    "prompt_logits_max_abs_diff_fp32": (fp32 - ref_fp32).abs().max().item(),
                    "decode_logits_max_abs_diff_bf16": (lg[1] - ref_logits[1]).abs().max().item(),
                }
            print(f"[{name}] check vs {a.attn[0]}: {rec['check']}")

        for impl in a.attn:  # warmup
            set_attn_impl(model, impl)
            for _ in range(a.warmup):
                generate(model, device, prompt_ids, n_new, detok)

        speeds = {impl: [] for impl in a.attn}
        for r in range(a.runs):  # interleave variants so thermal drift hits all of them alike
            for impl in a.attn:
                set_attn_impl(model, impl)
                _, tps, _ = generate(model, device, prompt_ids, n_new, detok)
                speeds[impl].append(tps)
        rec["tok_per_sec"] = {impl: stats(v) for impl, v in speeds.items()}
        rec["raw"] = speeds
        results["models"][name] = rec
        print(f"[{name}] " + " | ".join(
            f"{i}: {s['mean']:.2f} +/- {s['std']:.2f} median {s['median']:.2f} (min {s['min']:.2f}, max {s['max']:.2f})"
            for i, s in rec["tok_per_sec"].items()), flush=True)

        del model
        if device == "mps":
            torch.mps.empty_cache()
        if a.out:
            Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
