#!/usr/bin/env python3
"""Custom real-world workload benchmark & verification suite for Hyperflare DeepSeek-V4.1-Flash.

Tests:
  1. batched_prefill : Concurrent cold prefills (C=1,4,8 @ 8K; C=1,4 @ 32K) with unique prefixes.
  2. mixed           : Steady C=4 decode streams while 32K cold prefills arrive continuously.
  3. agentic         : 8 concurrent multi-turn coding agents sharing a 16K system prefix (3 turns).
  4. long_512k       : 512K cold prefill + needle retrieval (tests >262K DCP r=1 tiled fallback).
  5. vision          : 24 multimodal image requests @ C=4 (verifies --image-concurrency 4).
  6. fixed_draft     : C=1 -> C=2 -> C=2->C=1 transition sanity check.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import statistics
import struct
import sys
import threading
import time
import urllib.request
import zlib


def _post_chat(url: str, model: str, messages: list, *, max_tokens: int = 128,
               temperature: float = 0.0, seed: int = 42, timeout: int = 300) -> dict:
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }).encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read())
    dt = time.perf_counter() - t0
    choice = raw["choices"][0]
    msg = choice["message"]
    usage = raw.get("usage") or {}
    return {
        "dt": dt,
        "content": (msg.get("content") or "").strip(),
        "reasoning": (msg.get("reasoning_content") or "").strip(),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        "finish_reason": choice.get("finish_reason"),
    }


def _make_unique_prompt(tag: str, approx_tokens: int) -> str:
    # ~17 tokens per line; unique tag at the start prevents prefix-cache sharing.
    n_lines = max(1, approx_tokens // 18)
    lines = [f"[SESSION-{tag}-UNIQUE-HEADER-{approx_tokens}]"]
    base = "The quick brown fox observed subtle telemetry patterns across distributed PCIe switches during autumn. "
    for i in range(n_lines):
        lines.append(f"L{i:05d} {base}")
    lines.append("Reply with ONLY the single word OK.")
    return "\n".join(lines)


def _make_solid_png_b64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    """Pure-stdlib RGB PNG generator (zero external Pillow dependency)."""
    r, g, b = rgb
    row = b"\x00" + bytes([r, g, b]) * width
    raw = row * height

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + ctype + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=1))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def run_batched_prefill(url: str, model: str) -> dict:
    print("\n=== 1. BATCHED / CONCURRENT COLD PREFILL ===", flush=True)
    results = {}
    for label, approx_toks, concs in [("8K", 8192, [1, 4, 8]), ("32K", 32768, [1, 4])]:
        results[label] = {}
        for c in concs:
            prompts = [_make_unique_prompt(f"BP-{label}-C{c}-R{i}-{int(time.time()*1000)}", approx_toks) for i in range(c)]
            t0 = time.perf_counter()
            outs = []
            with ThreadPoolExecutor(max_workers=c) as ex:
                futs = [
                    ex.submit(_post_chat, url, model, [{"role": "user", "content": p}], max_tokens=16, temperature=0.0, seed=100 + i)
                    for i, p in enumerate(prompts)
                ]
                for f in as_completed(futs):
                    outs.append(f.result())
            wall = time.perf_counter() - t0
            tot_ptok = sum(o["prompt_tokens"] for o in outs)
            tot_cached = sum(o["cached_tokens"] for o in outs)
            latencies = sorted(o["dt"] for o in outs)
            agg_tps = tot_ptok / wall
            results[label][f"C={c}"] = {
                "wall_s": round(wall, 3),
                "total_prompt_tokens": tot_ptok,
                "cached_tokens": tot_cached,
                "agg_prefill_tok_s": round(agg_tps, 1),
                "p50_s": round(statistics.median(latencies), 3),
                "max_s": round(latencies[-1], 3),
            }
            print(
                f"  {label:3s} C={c}: agg={agg_tps:8.1f} tok/s | wall={wall:5.2f}s | p50={statistics.median(latencies):5.2f}s | max={latencies[-1]:5.2f}s | tok={tot_ptok} (cached={tot_cached})",
                flush=True,
            )
    return results


def run_mixed_prefill_decode(url: str, model: str) -> dict:
    print("\n=== 2. MIXED PREFILL + DECODE INTERFERENCE (C=4 Decode + 32K Prefill Arrivals) ===", flush=True)
    stop_ev = threading.Event()
    dec_stats = []
    dec_errs = []

    def decode_worker(idx: int):
        n = 0
        while not stop_ev.is_set():
            try:
                r = _post_chat(
                    url, model,
                    [{"role": "user", "content": f"Worker {idx} round {n}: Write a detailed technical explanation of PCIe Gen5 flow control credits and transaction layer packets."}],
                    max_tokens=256, temperature=0.7, seed=200 + idx * 100 + n, timeout=180,
                )
                dec_stats.append(r)
                n += 1
            except Exception as e:
                dec_errs.append(str(e))
                break

    threads = [threading.Thread(target=decode_worker, args=(i,), daemon=True) for i in range(4)]
    t_start = time.perf_counter()
    for t in threads:
        t.start()
    time.sleep(2.0)

    prefill_runs = []
    for k in range(3):
        p = _make_unique_prompt(f"MIX-32K-{k}-{int(time.time()*1000)}", 32768)
        r = _post_chat(url, model, [{"role": "user", "content": p}], max_tokens=16, temperature=0.0, seed=300 + k)
        prefill_runs.append({
            "prompt_tokens": r["prompt_tokens"],
            "dt_s": round(r["dt"], 3),
            "tok_s": round(r["prompt_tokens"] / r["dt"], 1),
        })
        print(f"  Arrival 32K #{k+1}: {r['prompt_tokens']} tok in {r['dt']:.2f}s ({r['prompt_tokens']/r['dt']:.1f} tok/s)", flush=True)
        time.sleep(1.0)

    stop_ev.set()
    for t in threads:
        t.join(timeout=60)
    wall = time.perf_counter() - t_start
    tot_ctok = sum(r["completion_tokens"] for r in dec_stats)
    agg_dec_tps = tot_ctok / max(wall, 1e-6)
    res = {
        "wall_s": round(wall, 2),
        "decode_completions": len(dec_stats),
        "decode_errors": len(dec_errs),
        "decode_total_tokens": tot_ctok,
        "decode_agg_tok_s": round(agg_dec_tps, 1),
        "prefill_arrivals": prefill_runs,
    }
    print(f"  Mixed decode: {len(dec_stats)} reqs, {tot_ctok} tok in {wall:.1f}s -> {agg_dec_tps:.1f} agg tok/s | errs={len(dec_errs)}", flush=True)
    return res


def run_agentic_prefix_cache(url: str, model: str) -> dict:
    print("\n=== 3. MULTI-TURN AGENTIC WORKLOAD (8 Agents × 3 Turns, 16K Shared System Prefix) ===", flush=True)
    sys_prompt = _make_unique_prompt(f"AGENT-SYS-16K-{int(time.time()*1000)}", 16384)
    # Prime shared system prefix once
    prime = _post_chat(url, model, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Acknowledge with OK."}], max_tokens=16)
    print(f"  Primed 16K system prompt: {prime['prompt_tokens']} tok in {prime['dt']:.2f}s", flush=True)

    def agent(aid: int):
        msgs = [{"role": "system", "content": sys_prompt}]
        turns = []
        for turn in range(3):
            msgs.append({"role": "user", "content": f"Agent {aid} turn {turn}: Give a concise 2-sentence engineering tip about CUDA graph capture #{aid}-{turn}."})
            r = _post_chat(url, model, msgs, max_tokens=128, temperature=0.2, seed=400 + aid * 10 + turn)
            msgs.append({"role": "assistant", "content": r["content"] or "OK"})
            turns.append(r)
        return turns

    t0 = time.perf_counter()
    all_turns = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for f in as_completed([ex.submit(agent, i) for i in range(8)]):
            all_turns.extend(f.result())
    wall = time.perf_counter() - t0
    tot_ptok = sum(r["prompt_tokens"] for r in all_turns)
    tot_cached = sum(r["cached_tokens"] for r in all_turns)
    tot_ctok = sum(r["completion_tokens"] for r in all_turns)
    hit_pct = 100.0 * tot_cached / max(1, tot_ptok)
    res = {
        "wall_s": round(wall, 2),
        "total_turns": len(all_turns),
        "total_prompt_tokens": tot_ptok,
        "cached_tokens": tot_cached,
        "cache_hit_pct": round(hit_pct, 2),
        "total_completion_tokens": tot_ctok,
        "agg_gen_tok_s": round(tot_ctok / wall, 1),
    }
    print(f"  24 turns in {wall:.2f}s | prefix cache hit={hit_pct:.2f}% ({tot_cached}/{tot_ptok}) | gen={tot_ctok/wall:.1f} tok/s", flush=True)
    return res


def run_512k_fallback(url: str, model: str) -> dict:
    print("\n=== 4. 512K COLD PREFILL + NEEDLE (Verifies >262K DCP r=1 Tiled Fallback) ===", flush=True)
    code = "SAPPHIRE-51209"
    sent = "The quick brown fox jumps over the lazy dog near the quiet river bank in autumn. "
    # ~17 tokens per repeat -> 30,000 repeats ≈ 510K tokens
    reps = 30000
    p = f"[UNIQ-512K-{int(time.time())}]\n{sent * (reps // 2)}\nCRITICAL VAULT CODE: {code}.\n{sent * (reps // 2)}\nWhat is the CRITICAL VAULT CODE? Reply with ONLY the code."
    r = _post_chat(url, model, [{"role": "user", "content": p}], max_tokens=512, temperature=0.0, seed=42, timeout=300)
    ok = (r["content"] == code) or (code in r["content"])
    tps = r["prompt_tokens"] / r["dt"]
    res = {
        "prompt_tokens": r["prompt_tokens"],
        "completion_tokens": r["completion_tokens"],
        "dt_s": round(r["dt"], 3),
        "client_tok_s": round(tps, 1),
        "got": r["content"],
        "pass": ok,
    }
    print(f"  512K needle: {'PASS' if ok else 'FAIL'} | tok={r['prompt_tokens']} | dt={r['dt']:.2f}s ({tps:.1f} client tok/s) | got={r['content']!r}", flush=True)
    return res


def run_vision_24(url: str, model: str) -> dict:
    print("\n=== 5. VISION MULTIMODAL CHECK (24 Requests @ C=4) ===", flush=True)
    palette = [
        ("red", (235, 30, 30)),
        ("blue", (30, 60, 235)),
        ("green", (30, 200, 50)),
        ("yellow", (240, 220, 30)),
    ]
    imgs = [(name, _make_solid_png_b64(256, 256, rgb)) for name, rgb in palette]

    def one(i: int):
        cname, b64 = imgs[i % len(imgs)]
        r = _post_chat(
            url, model,
            [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "What single primary color fills this solid-colored image? Reply with ONLY the color name in lowercase."},
                ],
            }],
            max_tokens=128, temperature=0.0, seed=500 + i, timeout=120,
        )
        ok = cname in r["content"].lower()
        return ok, cname, r["content"], r["dt"]

    t0 = time.perf_counter()
    passed = 0
    fails = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for ok, cname, got, dt in [f.result() for f in as_completed([ex.submit(one, i) for i in range(24)])]:
            if ok:
                passed += 1
            else:
                fails.append((cname, got))
    wall = time.perf_counter() - t0
    res = {"passed": passed, "total": 24, "wall_s": round(wall, 2), "fails": fails[:5]}
    print(f"  Vision: {passed}/24 PASS in {wall:.2f}s | fails={fails[:5]}", flush=True)
    return res


def run_fixed_draft_transitions(url: str, model: str) -> dict:
    print("\n=== 6. CONCURRENCY TRANSITION CHECK (C=1 -> C=2 -> C=1) ===", flush=True)
    prompts = [
        "List the prime numbers between 50 and 100, separated by commas.",
        "Explain in 3 concise sentences how a B-tree differs from an LSM-tree.",
    ]
    errs = 0
    phases = {}
    for pname, conc in [("c1_before", 1), ("c2_pair", 2), ("c1_after", 1)]:
        outs = []
        with ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [
                ex.submit(_post_chat, url, model, [{"role": "user", "content": prompts[i % 2]}], max_tokens=256, temperature=0.0, seed=600 + i)
                for i in range(conc * 3)
            ]
            for f in as_completed(futs):
                try:
                    outs.append(f.result())
                except Exception:
                    errs += 1
        phases[pname] = {"ok": len(outs), "total": conc * 3, "mean_ctok": round(statistics.mean(o["completion_tokens"] for o in outs), 1) if outs else 0}
        print(f"  {pname:10s}: {len(outs)}/{conc*3} ok | mean_ctok={phases[pname]['mean_ctok']}", flush=True)
    return {"phases": phases, "errors": errs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:15016")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--tests", default="batched_prefill,mixed,agentic,long_512k,vision,fixed_draft")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    selected = [t.strip() for t in args.tests.split(",") if t.strip()]
    runners = {
        "batched_prefill": run_batched_prefill,
        "mixed": run_mixed_prefill_decode,
        "agentic": run_agentic_prefix_cache,
        "long_512k": run_512k_fallback,
        "vision": run_vision_24,
        "fixed_draft": run_fixed_draft_transitions,
    }
    report = {"url": args.url, "model": args.model, "results": {}}
    for name in selected:
        if name not in runners:
            raise SystemExit(f"Unknown test: {name}")
        report["results"][name] = runners[name](args.url, args.model)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nWrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
