#!/usr/bin/env python3
"""GVR mechanism probe: does generate+self-verify actually work on MiniCPM5?
Exp1: N=8 official-sampling on AIME24+25 -> single/avg/majority/pass@8
Exp2: official-rubric self-verification on all 480 samples -> judge precision/lift/selection curves
Ground truth: task jsonl gold answers. Same grading as bench.py.
"""
import argparse, json, os, re, time, threading, statistics
from concurrent.futures import ThreadPoolExecutor
import requests

LOCK = threading.Lock()
DONE = [0]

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
    return False

def chat(port, model, messages, max_tokens, timeout):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
    for attempt in range(3):
        try:
            r = requests.post(f"http://localhost:{port}/v1/chat/completions",
                headers={"Content-Type": "application/json"}, json=body, timeout=timeout)
            r.raise_for_status()
            d = r.json()["choices"][0]["message"]
            return d.get("content") or ""
        except Exception as e:
            if attempt == 2:
                return ""
            time.sleep(5 * (attempt + 1))

GEN_MAXTOK = 12288
VERIFY_MAXTOK = 4096

VERIFY_TMPL = """## Instruction

Your task is to evaluate the quality of a solution to a math problem. The problem asks for a numeric answer; the solution should present the answer and a rigorous derivation proving that the answer is valid.

Please evaluate the solution and score it according to the following criteria:
- If the solution is completely correct, with all steps executed properly and clearly demonstrated, then the score is 1
- If the solution is generally correct, but with some details omitted or minor errors, then the score is 0.5
- If the solution does not actually address the required problem, contains fatal errors, or has severe omissions, then the score is 0
- The final answer must follow from the derivation; a correct final answer with a broken derivation must NOT be scored 1

Please carefully reason out and analyze the quality of the solution below, and in your final response present a detailed evaluation of the solution's quality followed by your score. Your response should be in the following format:

Here is my evaluation of the solution:
... // Your evaluation here. You are required to present in detail the key steps of the solution or the steps for which you had doubts regarding their correctness, and explicitly analyze whether each step is accurate: for correct steps, explain why you initially doubted their correctness and why they are indeed correct; for erroneous steps, explain the reason for the error and the impact of that error on the solution.

Based on my evaluation, the final overall score should be:
\\boxed{{...}} // where ... should be the final overall score (0, 0.5, or 1, and nothing else) based on the above criteria

---

Here is your task input:

## Problem
{statement}

## Solution
{proof}"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--model", default="minicpm5-15b-a2.5b")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    problems = []
    for tf in args.tasks:
        for line in open(tf, encoding="utf-8"):
            line = line.strip()
            if line:
                problems.append(json.loads(line))
    print(f"[probe] {len(problems)} problems x N={args.n}, conc={args.n and args.conc}", flush=True)

    jobs = [(pi, si, p) for pi, p in enumerate(problems) for si in range(args.n)]
    results = [None] * len(jobs)
    ckpt = args.out + ".gen.json"
    if args.resume and os.path.exists(ckpt):
        results = json.load(open(ckpt, encoding="utf-8"))
        print(f"[probe] resumed {len(results)} generated samples from checkpoint", flush=True)

    def gen_one(job):
        pi, si, p = job
        t0 = time.time()
        content = chat(args.port, args.model,
                       [{"role": "user", "content": p["prompt"]}], GEN_MAXTOK, 1800)
        pred = extract_boxed(content)
        if pred is None:
            pred = last_number(content.split("\\boxed")[-1]) if "\\boxed" in content else last_number(content)
        ok = grade(pred, p["answer"])
        with LOCK:
            DONE[0] += 1
            if DONE[0] % 40 == 0:
                print(f"[gen {DONE[0]}/{len(jobs)}] elapsed={time.time()-T0:.0f}s", flush=True)
        return {"pi": pi, "si": si, "pred": norm(pred), "ok": ok,
                "gen_len": len(content) // 4, "sec": round(time.time() - t0, 1), "content": content}

    if args.resume and results and isinstance(results[0], dict) and "judge" not in results[0]:
        gen_time = 0
        print(f"[probe] generation skipped (resumed {len(results)} samples)", flush=True)
    else:
        T0 = time.time()
        with ThreadPoolExecutor(max_workers=args.conc) as ex:
            results = list(ex.map(gen_one, jobs))
        gen_time = time.time() - T0
        json.dump(results, open(ckpt, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[probe] generation done in {gen_time:.0f}s (checkpoint saved)", flush=True)

    # per-sample aggregate
    oks = [r["ok"] for r in results]
    single_pass = sum(oks) / len(oks)

    # ---- Exp2: self-verification on every sample ----
    DONE[0] = 0
    def verify_one(r):
        p = problems[r["pi"]]
        if not r["content"]:
            r["judge"] = None
            return r
        v = chat(args.port, args.model,
                 [{"role": "user", "content": VERIFY_TMPL.format(statement=p["prompt"], proof=r["content"])}],
                 VERIFY_MAXTOK, 1200)
        m = re.findall(r"\\boxed\{(1\.0|1|0\.5|0\.0|0)\}", v)
        try:
            r["judge"] = float(m[-1]) if m else None
        except ValueError:
            r["judge"] = None
        with LOCK:
            DONE[0] += 1
            if DONE[0] % 40 == 0:
                print(f"[verify {DONE[0]}/{len(jobs)}] elapsed={time.time()-T0:.0f}s", flush=True)
        return r

    T1 = time.time()
    with ThreadPoolExecutor(max_workers=args.conc) as ex:
        results = list(ex.map(verify_one, results))
    verify_time = time.time() - T1
    print(f"[probe] verification done in {verify_time:.0f}s", flush=True)

    # ---- metrics ----
    per_problem = []
    for pi, p in enumerate(problems):
        samples = sorted([r for r in results if r["pi"] == pi], key=lambda r: r["si"])
        per_problem.append({"pid": p.get("id", pi), "gold": p["answer"],
                            "samples": [{k: r[k] for k in ("pred", "ok", "judge", "gen_len", "sec")} for r in samples]})

    # avg@8 / pass@8 / majority@8
    avgs, passes, maj_correct = [], [], 0
    for pp in per_problem:
        ss = pp["samples"]
        avgs.append(sum(1 for s in ss if s["ok"]) / len(ss))
        passes.append(1.0 if any(s["ok"] for s in ss) else 0.0)
        cnt = {}
        for s in ss:
            if s["pred"] is not None:
                cnt[s["pred"]] = cnt.get(s["pred"], 0) + 1
        if cnt:
            top = max(cnt.values())
            winners = [k for k, v in cnt.items() if v == top]
            maj = 1.0 if len(winners) == 1 and grade(winners[0], pp["gold"]) else 0.0
        else:
            maj = 0.0
        maj_correct += maj
    avg8 = sum(avgs) / len(avgs)
    pass8 = sum(passes) / len(passes)
    majority8 = maj_correct / len(per_problem)

    # judge metrics
    labeled = [(r["judge"], r["ok"]) for r in results if r["judge"] is not None]
    n_j = len(labeled)
    j1 = [ok for j, ok in labeled if j >= 1.0]
    j1_true = sum(j1)
    precision_at_1 = (j1_true / len(j1)) if j1 else None
    base_rate = single_pass
    lift = (precision_at_1 / base_rate) if precision_at_1 else None
    # correlation between judge score and correctness (point-biserial on judge>=1)
    if n_j:
        import math
        x = [1.0 if j >= 1.0 else 0.0 for j, ok in labeled]
        y = [1.0 if ok else 0.0 for j, ok in labeled]
        mx, my = sum(x)/n_j, sum(y)/n_j
        cov = sum((a-mx)*(b-my) for a, b in zip(x, y))
        sx = math.sqrt(sum((a-mx)**2 for a in x)); sy = math.sqrt(sum((b-my)**2 for b in y))
        corr = cov/(sx*sy) if sx*sy else None
    else:
        corr = None

    # judge-top1 selection: per problem pick sample with max judge (tie -> first), grade it
    sel_correct, sel_n = 0, 0
    for pp in per_problem:
        ss = [(s["judge"] if s["judge"] is not None else -1, s) for s in pp["samples"]]
        best = max(ss, key=lambda t: t[0])[1]
        sel_correct += best["ok"]; sel_n += 1
    judge_top1 = sel_correct / sel_n

    summary = {
        "n_problems": len(problems), "n": args.n, "n_samples": len(results),
        "gen_sec": round(gen_time), "verify_sec": round(verify_time),
        "single_pass": round(single_pass, 4),
        "avg8": round(avg8, 4), "majority8": round(majority8, 4), "pass8": round(pass8, 4),
        "judge_top1_select": round(judge_top1, 4),
        "judge_n_scored": n_j,
        "judge_precision_at_1": round(precision_at_1, 4) if precision_at_1 is not None else None,
        "judge_lift_over_base": round(lift, 3) if lift is not None else None,
        "judge_corr_ge1": round(corr, 3) if corr is not None else None,
        "mean_gen_tokens": round(statistics.mean(r["gen_len"] for r in results)),
    }
    out = {"summary": summary, "per_problem": per_problem}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[SUMMARY] " + json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
