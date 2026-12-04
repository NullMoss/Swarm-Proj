"""Run all four systems on the GSM8K sample and save per-problem results.

Examples
  python run_experiments.py --list-models            # see which models your key can use
  python run_experiments.py --model gemini-2.5-flash-lite --n 100
  python run_experiments.py --mock --n 100           # offline test, no API key needed

Safe to stop and rerun: finished problems are skipped and every model reply is
cached in results/cache.sqlite, so a rerun after a rate limit resumes for free.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from mas.answer import same, fmt
from mas.llm import GeminiLLM, MockLLM, DailyQuotaExceeded, load_api_key, list_models
from mas.systems import MultiAgentSolver, run_cot, run_single

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "gemini-flash-lite-latest"


def load_problems(n, data="gsm8k_test_sample100.jsonl"):
    rows = [json.loads(l) for l in open(ROOT / "data" / data)]
    return rows[:n]


def make_llm(args, problems):
    cache = ROOT / "results" / ("cache_mock.sqlite" if args.mock else "cache.sqlite")
    if args.mock:
        return MockLLM(problems, p_correct=0.7, seed=1, cache_path=cache, use_cache=not args.no_cache)
    key = load_api_key()
    if not key:
        sys.exit("No API key found. Set GEMINI_API_KEY (or put GEMINI_API_KEY=... in a .env file).")
    return GeminiLLM(args.model, key, rpm=args.rpm, thinking=args.thinking,
                     cache_path=cache, use_cache=not args.no_cache)


def solve_problem(llm, mas, p):
    gold = float(p["answer"])
    out = {"id": p["id"], "question": p["question"], "gold": gold, "systems": {}}
    results = [run_single(llm, p["question"]), run_cot(llm, p["question"])]
    vote, debate = mas.run(p["question"])
    results += [vote, debate]
    for r in results:
        out["systems"][r.system] = {"answer": r.answer, "correct": same(r.answer, gold), **r.cost()}
    out["debate_trace"] = debate.trace
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--data", default="gsm8k_test_sample100.jsonl",
                    help="problem file in data/ (e.g. gsmhard_sample100.jsonl)")
    ap.add_argument("--rpm", type=float, default=8, help="max requests per minute (free tier is low)")
    ap.add_argument("--workers", type=int, default=2, help="problems solved in parallel")
    ap.add_argument("--rounds", type=int, default=2, help="max debate rounds")
    ap.add_argument("--critic-on-consensus", action="store_true",
                    help="run the critic even when all solvers agree (costs more)")
    ap.add_argument("--thinking", default="auto", choices=["auto", "off"])
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        key = load_api_key() or sys.exit("No API key found.")
        for m in list_models(key):
            print(m)
        return

    problems = load_problems(args.n, args.data)
    llm = make_llm(args, problems)
    mas = MultiAgentSolver(llm, max_rounds=args.rounds, critic_on_consensus=args.critic_on_consensus)
    run_name = args.run_name or ("mock" if args.mock else "main")
    out_dir = ROOT / "results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in open(out_path) if l.strip()}
    todo = [p for p in problems if p["id"] not in done]
    (out_dir / "config.json").write_text(json.dumps(
        {"model": "mock" if args.mock else args.model, "rounds": args.rounds,
         "critic_on_consensus": args.critic_on_consensus, "n": len(problems), "data": args.data,
         "thinking": args.thinking}, indent=2))
    print(f"{len(done)} problems already done, {len(todo)} to go -> {out_path}")

    lock = threading.Lock()
    t0 = time.time()
    finished = 0
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(solve_problem, llm, mas, p): p for p in todo}
            for f in as_completed(futs):
                res = f.result()
                with lock, open(out_path, "a") as fh:
                    fh.write(json.dumps(res) + "\n")
                finished += 1
                s = res["systems"]
                marks = " ".join(f"{k}:{'Y' if v['correct'] else 'n'}" for k, v in s.items())
                print(f"[{len(done)+finished}/{len(problems)}] {res['id']} gold={fmt(res['gold'])} "
                      f"{marks}  api_calls_so_far={llm.api_calls}  {time.time()-t0:.0f}s", flush=True)
    except DailyQuotaExceeded as e:
        print("\nDaily free quota used up. Progress is saved; rerun the same command after "
              "the quota resets (midnight Pacific time) or with another --model.\n", e)
        sys.exit(2)
    print("Done. Now run: python analyze.py --run", run_name)


if __name__ == "__main__":
    main()
