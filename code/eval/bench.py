#!/usr/bin/env python3
"""Math benchmark harness: runs tasks against an OpenAI-compatible API."""
import argparse, json, os, re, time, threading
from concurrent.futures import ThreadPoolExecutor
import requests

def extract_boxed(text):
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    return m[-1].strip() if m else None

def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
    return nums[-1] if nums else None

def norm(s):
    if s is None: return None
    s = str(s).strip().replace(",", "").replace("$", "").replace(" ", "")
    s = re.sub(r"\\?(text|mathrm)\{", "", s).replace("}", "").rstrip(".")
    return s

def grade(pred, gold):
    p, g = norm(pred), norm(gold)
    if p is None: return False
    if p == g: return True
    try:
        if abs(float(p) - float(g)) < 1e-6: return True
    except Exception: pass
    try:
        from fractions import Fraction
        if p.startswith("\\frac"): p = p[5:]
        if g.startswith("\\frac"): g = g[5:]
        if abs(float(Fraction(p)) - float(Fraction(g))) < 1e-6: return True
    except Exception: pass
    try:
        import sympy
        from sympy.parsing.latex import parse_latex
        if parse_latex(p).equals(parse_latex(g)): return True
    except Exception: pass
    return False

def ask(port, model, prompt, max_tokens, timeout, thinking=False, official_sampling=False, completions=False,
        reasoning_effort=None, temperature=None, top_p=None):
    if completions:
        r = requests.post(f"http://localhost:{port}/v1/completions",
            headers={"Content-Type": "application/json"},
            json={"model": model, "prompt": prompt, "max_tokens": max_tokens,
                  "temperature": 0},
            timeout=timeout)
        r.raise_for_status()
        return (r.json()["choices"][0].get("text") or ""), ""
    if reasoning_effort:
        kw = {"reasoning_effort": reasoning_effort}
    else:
        kw = {"enable_thinking": bool(thinking)}
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens,
              "chat_template_kwargs": kw}
    if temperature is not None:
        body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
    elif official_sampling:
        body.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5})
    else:
        body["temperature"] = 0
    r = requests.post(f"http://localhost:{port}/v1/chat/completions",
        headers={"Content-Type": "application/json"}, json=body, timeout=timeout)
    r.raise_for_status()
    d = r.json()["choices"][0]["message"]
    return (d.get("content") or ""), (d.get("reasoning_content") or "")

def run_item(port, model, item, max_tokens, timeout, thinking=False, official_sampling=False, completions=False,
             reasoning_effort=None, temperature=None, top_p=None):
    t0 = time.time()
    try:
        content, _ = ask(port, model, item["prompt"], max_tokens, timeout, thinking, official_sampling, completions,
                         reasoning_effort, temperature, top_p)
        pred = extract_boxed(content)
        if pred is None: pred = last_number(content.split("\\boxed")[-1]) if "\\boxed" in content else last_number(content)
        ok = grade(pred, item["answer"])
        return {"id": item["id"], "ok": ok, "pred": pred, "gold": item["answer"],
                "gen_len": len(content), "sec": round(time.time()-t0, 1), "err": None}
    except Exception as e:
        return {"id": item["id"], "ok": False, "pred": None, "gold": item["answer"],
                "gen_len": 0, "sec": round(time.time()-t0, 1), "err": str(e)[:200]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True)  # jsonl file
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--official-sampling", action="store_true")
    ap.add_argument("--completions", action="store_true")
    ap.add_argument("--reasoning-effort", choices=["high", "medium", "low"], default=None,
                    help="chat_template_kwargs for effort-based thinking models (e.g. K2-Horizon)")
    ap.add_argument("--temp", type=float, default=None, help="override sampling temperature")
    ap.add_argument("--top-p", type=float, default=None, help="override top_p (used with --temp)")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.tasks, encoding="utf-8")]
    print(f"[bench] {len(items)} items, conc={args.conc}, port={args.port}", flush=True)
    results, lock = [], threading.Lock()
    done = [0]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = [ex.submit(run_item, args.port, args.model, it, args.max_tokens, args.timeout, args.thinking,
                          args.official_sampling, args.completions, args.reasoning_effort, args.temp, args.top_p)
                for it in items]
        for f in futs:
            r = f.result()
            with lock:
                results.append(r); done[0] += 1
                if done[0] % 25 == 0 or done[0] == len(items):
                    acc = sum(1 for x in results if x["ok"]) / len(results)
                    print(f"[{done[0]}/{len(items)}] acc={acc:.3f} elapsed={time.time()-t0:.0f}s", flush=True)

    acc = sum(1 for x in results if x["ok"]) / len(results)
    out = {"accuracy": acc, "n": len(results), "total_sec": round(time.time()-t0, 1), "results": results}
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"[DONE] accuracy={acc:.4f} ({sum(1 for x in results if x['ok'])}/{len(results)}) in {out['total_sec']}s", flush=True)

if __name__ == "__main__":
    main()
