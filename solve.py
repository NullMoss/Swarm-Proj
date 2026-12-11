"""Watch the agents solve one problem, step by step.

  python solve.py                      # default: a problem where debate fixed a wrong majority
  python solve.py --id test-1060       # a specific problem from the 100-problem sample
  python solve.py --question "Tom has 3 apples and buys 4 more. How many apples does he have?"
  python solve.py --mock               # no API key needed (fake model, for checking the code runs)

Replies cached during the experiment are reused, so replaying a problem from the
sample costs no API calls. Add --fresh to force new API calls.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from mas.answer import fmt, same
from mas.llm import GeminiLLM, MockLLM, load_api_key
from mas.systems import MultiAgentSolver, run_cot, run_single

ROOT = Path(__file__).resolve().parent
B, DIM, G, R, Y, C, X = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[0m"


def short(text, n=14):
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if len(lines) > n:
        lines = lines[: n - 2] + ["..."] + lines[-1:]
    return textwrap.indent("\n".join(lines), "    ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id")
    ap.add_argument("--question")
    ap.add_argument("--model", default=None)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore the cache")
    ap.add_argument("--full", action="store_true", help="print full agent outputs")
    args = ap.parse_args()

    problems = [json.loads(l) for l in open(ROOT / "data" / "gsm8k_test_sample100.jsonl")]
    gold = None
    if args.question:
        q = args.question
    else:
        pid = args.id
        if pid is None:
            ex = ROOT / "results" / "main" / "summary.json"
            fixed = json.loads(ex.read_text())["debate"]["fixed_by_debate"] if ex.exists() else []
            pid = fixed[0] if fixed else problems[0]["id"]
        p = next((p for p in problems if p["id"] == pid), None) or sys.exit(f"unknown id {pid}")
        q, gold = p["question"], float(p["answer"])

    cfg_path = ROOT / "results" / "main" / "config.json"
    model = args.model or (json.loads(cfg_path.read_text())["model"] if cfg_path.exists()
                           else "gemini-flash-lite-latest")
    if args.mock:
        llm = MockLLM(problems + ([{"question": q, "answer": "0"}] if args.question else []),
                      cache_path=None)
    else:
        key = load_api_key() or sys.exit("Set GEMINI_API_KEY first (see README).")
        llm = GeminiLLM(model, key, rpm=10, cache_path=ROOT / "results" / "cache.sqlite",
                        use_cache=not args.fresh)

    n = 100 if args.full else 14
    print(f"\n{B}PROBLEM{X}\n" + textwrap.fill(q, 90) + "\n")

    def on_event(e):
        t = e["type"]
        if t == "solve":
            print(f"{C}{B}[{e['agent']}]{X} solves -> answer {B}{fmt(e['answer'])}{X}")
            print(DIM + short(e["text"], n) + X + "\n")
        elif t == "critic":
            print(f"{Y}{B}[Critic] round {e['round']} review{X}")
            for a, v in e["verdicts"].items():
                col = G if v["verdict"] == "CORRECT" else R
                print(f"   {a:9s} {col}{v['verdict']}{X} {DIM}{v['first_error'][:200]}{X}")
            print()
        elif t == "revise":
            ch = "kept" if e["before"] == e["after"] else "CHANGED"
            print(f"{C}{B}[{e['agent']}]{X} revises (round {e['round']}): "
                  f"{fmt(e['before'])} -> {B}{fmt(e['after'])}{X} ({ch})")
            print(DIM + short(e["text"], n) + X + "\n")
        elif t == "tiebreak":
            print(f"{Y}{B}[Critic] tie-break{X} between {[fmt(c) for c in e['candidates']]} "
                  f"-> {fmt(e['chosen'])}  {DIM}{e['reason']}{X}\n")
        elif t == "final":
            print(f"{B}[Aggregator]{X} final answers {[fmt(a) for a in e['final_answers']]} "
                  f"-> majority {B}{fmt(e['answer'])}{X}  {DIM}({e['stop_reason']}){X}\n")

    mas = MultiAgentSolver(llm, max_rounds=args.rounds)
    vote, debate = mas.run(q, on_event=on_event)
    single, cot = run_single(llm, q), run_cot(llm, q)

    print(f"{B}COMPARISON{X}" + (f"   (correct answer: {fmt(gold)})" if gold is not None else ""))
    for r in (single, cot, vote, debate):
        c = r.cost()
        mark = "" if gold is None else (f"{G}correct{X}" if same(r.answer, gold) else f"{R}wrong{X}")
        print(f"  {r.system:7s} answer={fmt(r.answer):>8s}  calls={c['api_calls']:2d}  "
              f"tokens={c['total_tokens']:6d}  {mark}")
    cached = sum(c.cached for c in debate.calls)
    print(f"{DIM}  ({cached}/{len(debate.calls)} debate calls served from cache){X}\n")


if __name__ == "__main__":
    main()
