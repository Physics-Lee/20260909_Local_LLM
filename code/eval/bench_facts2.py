#!/usr/bin/env python3
"""Factuality/knowledge benchmark harness (SimpleQA EN/ZH, MMLU-Pro).
Same output schema family as bench.py but with per-item dual grading:
  --grade exact : SimpleQA-style, ok_strict = normalized equality,
                  ok_loose = gold contained in normalized response
  --grade letter: A-J letter extraction (MMLU-Pro 10-way)
Protocol: chat completions, greedy by default; think-only models should pass
--temp 0.6 --top-p 0.95. Non-thinking forced for Qwen3 hybrids via
chat_template_kwargs (same as bench.py default path).
"""
import argparse, json, re, string, time
from concurrent.futures import ThreadPoolExecutor
import requests

def norm_en(s):
    if s is None: return ""
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    for art in ("the ", "a ", "an "):
        if s.startswith(art): s = s[len(art):]
    return s.strip()

def norm_zh(s):
    if s is None: return ""
    s = str(s).lower().strip()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[。，、！？：；（）「」『』“”‘’《》〈〉·—…%～￥]", "", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return s.strip()

def grade_exact(pred, gold, zh=False):
    n = norm_zh if zh else norm_en
    p, g = n(pred), n(gold)
    if not p: return False, False
    strict = (p == g)
    loose = strict or (g and g in p)
    return strict, loose

def grade_letter(pred, gold):
    t = str(pred or "")
    core = re.sub(r"(?s)<think>.*?</think>", " ", t)
    up = core.upper()
    got = None
    # 1) letter right after the LAST marker word (answer/option/答案/选项...)
    for m in re.finditer(r"(?:ANSWER|OPTION|CHOICE|\u7b54\u6848|\u9009\u9879|\u9009\u62e9|\u6545\u9009)[^A-J]{0,12}\b([A-J])\b", up):
        got = m.group(1)
    if got is None:
        # 2) short: first standalone letter; long rambling: last standalone letter
        ms = [x for x in re.findall(r"\b([A-J])\b", up) if not (x == "I" and len(up) > 8)]
        if ms:
            got = ms[0] if len(up) < 120 else ms[-1]
        else:
            m = re.match(r"^([A-J])(?:[\s\.\:\uff0c\u3002]|$)", up.strip())
            got = m.group(1) if m else None
    ok = got is not None and got == str(gold).upper().strip()
    return ok, ok

def ask(port, model, prompt, max_tokens, timeout, temperature, top_p):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
    if temperature is not None:
        body["temperature"] = temperature
        if top_p is not None: body["top_p"] = top_p
    else:
        body["temperature"] = 0
    r = requests.post(f"http://localhost:{port}/v1/chat/completions",
                      headers={"Content-Type": "application/json"}, json=body, timeout=timeout)
    r.raise_for_status()
    d = r.json()["choices"][0]["message"]
    return (d.get("content") or ""), (d.get("reasoning_content") or "")

def run_item(port, model, item, max_tokens, timeout, temperature, top_p, grade, zh):
    t0 = time.time()
    try:
        content, reasoning = ask(port, model, item["prompt"], max_tokens, timeout, temperature, top_p)
        # if a reasoning model emptied content into reasoning_content, grade over both
        text = content.strip() if content.strip() else reasoning.strip()
        if grade == "letter":
            ok, ok2 = grade_letter(text, item["answer"])
        else:
            ok, ok2 = grade_exact(text, item["answer"], zh)
        return {"id": item["id"], "ok_strict": ok, "ok_loose": ok2, "pred": text[:200],
                "gold": item["answer"], "gen_len": len(text), "reason_len": len(reasoning),
                "sec": round(time.time() - t0, 1), "err": None}
    except Exception as e:
        return {"id": item["id"], "ok_strict": False, "ok_loose": False, "pred": None,
                "gold": item["answer"], "gen_len": 0, "reason_len": 0,
                "sec": round(time.time() - t0, 1), "err": str(e)[:200]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--grade", choices=["exact", "letter"], default="exact")
    ap.add_argument("--zh", action="store_true")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.tasks, encoding="utf-8")]
    print(f"[bench_facts] {len(items)} items grade={args.grade} conc={args.conc}", flush=True)
    results, done, t0 = [], [0], time.time()
    with ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = [ex.submit(run_item, args.port, args.model, it, args.max_tokens, args.timeout,
                          args.temp, args.top_p, args.grade, args.zh) for it in items]
        for f in futs:
            r = f.result()
            results.append(r); done[0] += 1
            if done[0] % 250 == 0 or done[0] == len(items):
                print(f"[{done[0]}/{len(items)}] strict={sum(1 for x in results if x['ok_strict'])/done[0]:.3f} "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)
    n = len(results)
    errs = sum(1 for x in results if x["err"])
    out = {"accuracy_strict": sum(1 for x in results if x["ok_strict"]) / n,
           "accuracy_loose": sum(1 for x in results if x["ok_loose"]) / n,
           "n": n, "err_rate": errs / n, "total_sec": round(time.time() - t0, 1),
           "grade": args.grade, "model_alias": args.model, "results": results}
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"[DONE] strict={out['accuracy_strict']:.4f} loose={out['accuracy_loose']:.4f} "
          f"err={out['err_rate']:.3f} in {out['total_sec']}s", flush=True)

if __name__ == "__main__":
    main()
