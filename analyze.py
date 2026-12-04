"""Summarize a run: accuracy with 95% CIs, cost per problem, debate statistics,
example problems, and charts.

  python analyze.py --run main
Writes results/<run>/summary.json, summary.md and figures/<run>_*.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYSTEMS = ["single", "cot", "vote", "debate"]
LABELS = {"single": "Single agent\n(direct)", "cot": "Single agent\n(CoT)",
          "vote": "3 agents\n(vote, no debate)", "debate": "Full system\n(critic + debate)"}
SHORT = {"single": "Single agent (direct answer)", "cot": "Single agent (chain-of-thought)",
         "vote": "3 solvers, majority vote", "debate": "Full system (critic + debate)"}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(b, c):
    """Exact two-sided McNemar test on discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    args = ap.parse_args()
    d = ROOT / "results" / args.run
    rows = [json.loads(l) for l in open(d / "results.jsonl") if l.strip()]
    rows.sort(key=lambda r: int(r["id"].split("-")[1]))
    n = len(rows)
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}

    summary = {"run": args.run, "n": n, "config": cfg, "systems": {}}
    for s in SYSTEMS:
        k = sum(r["systems"][s]["correct"] for r in rows)
        lo, hi = wilson(k, n)
        avg = lambda f: sum(r["systems"][s][f] for r in rows) / n
        summary["systems"][s] = {
            "correct": k, "accuracy": k / n, "ci95": [lo, hi],
            "api_calls": avg("api_calls"), "total_tokens": avg("total_tokens"),
            "prompt_tokens": avg("prompt_tokens"), "output_tokens": avg("output_tokens"),
        }

    # Debate dynamics
    unanimous0 = 0; unanimous_wrong0 = 0; entered = 0; ties = 0
    fixed, broken = [], []
    flips_good = flips_bad = 0
    rounds_used = []
    critic_flag_correct = critic_flag_total = critic_miss = 0
    for r in rows:
        tr = r["debate_trace"]
        solves = [e for e in tr if e["type"] == "solve"]
        ans0 = [e["answer"] for e in solves]
        if len(set(ans0)) == 1:
            unanimous0 += 1
            if not r["systems"]["vote"]["correct"]:
                unanimous_wrong0 += 1
        crit = [e for e in tr if e["type"] == "critic"]
        if crit:
            entered += 1
            rounds_used.append(max(e["round"] for e in crit))
            # critic quality on round-1 verdicts vs. ground truth
            names = {"algebra": 0, "backward": 1, "estimate": 2}
            for agent, v in crit[0]["verdicts"].items():
                i = names.get(agent)
                if i is None or i >= len(ans0):
                    continue
                wrong = ans0[i] is None or abs(ans0[i] - r["gold"]) > 1e-4 * max(1, abs(r["gold"]))
                if v["verdict"] == "INCORRECT":
                    critic_flag_total += 1
                    critic_flag_correct += wrong
                elif wrong:
                    critic_miss += 1
        if any(e["type"] == "tiebreak" for e in tr):
            ties += 1
        for e in tr:
            if e["type"] == "revise" and e["before"] != e["after"]:
                g = r["gold"]
                ok = lambda x: x is not None and abs(x - g) <= 1e-4 * max(1, abs(g))
                if ok(e["after"]) and not ok(e["before"]):
                    flips_good += 1
                elif ok(e["before"]) and not ok(e["after"]):
                    flips_bad += 1
        v, db = r["systems"]["vote"]["correct"], r["systems"]["debate"]["correct"]
        if db and not v:
            fixed.append(r["id"])
        if v and not db:
            broken.append(r["id"])

    b = sum(1 for r in rows if r["systems"]["debate"]["correct"] and not r["systems"]["vote"]["correct"])
    c = sum(1 for r in rows if r["systems"]["vote"]["correct"] and not r["systems"]["debate"]["correct"])
    b2 = sum(1 for r in rows if r["systems"]["debate"]["correct"] and not r["systems"]["cot"]["correct"])
    c2 = sum(1 for r in rows if r["systems"]["cot"]["correct"] and not r["systems"]["debate"]["correct"])
    summary["debate"] = {
        "unanimous_first_round": unanimous0, "unanimous_but_wrong": unanimous_wrong0,
        "problems_with_critic": entered, "tie_breaks": ties,
        "avg_rounds_when_debating": (sum(rounds_used) / len(rounds_used)) if rounds_used else 0,
        "revisions_wrong_to_right": flips_good, "revisions_right_to_wrong": flips_bad,
        "critic_flags": critic_flag_total, "critic_flags_that_were_really_wrong": critic_flag_correct,
        "critic_missed_wrong_solutions": critic_miss,
        "fixed_by_debate": fixed, "broken_by_debate": broken,
        "mcnemar_debate_vs_vote_p": mcnemar_p(b, c),
        "mcnemar_debate_vs_cot_p": mcnemar_p(b2, c2),
    }
    summary["ablation"] = ablation(rows, n, summary)
    (d / "summary.json").write_text(json.dumps(summary, indent=2))

    # Markdown table
    lines = ["| System | Accuracy | 95% CI | API calls / problem | Tokens / problem |",
             "|---|---|---|---|---|"]
    for s in SYSTEMS:
        x = summary["systems"][s]
        lines.append(f"| {SHORT[s]} | {x['accuracy']*100:.0f}% ({x['correct']}/{n}) | "
                     f"{x['ci95'][0]*100:.0f}-{x['ci95'][1]*100:.0f}% | {x['api_calls']:.2f} | "
                     f"{x['total_tokens']:.0f} |")
    lines.append("")
    lines.append("```\n" + json.dumps(summary["debate"], indent=2) + "\n```")
    (d / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    make_charts(summary, args.run)


def _ok(x, g):
    return x is not None and abs(x - g) <= 1e-4 * max(1, abs(g))


def ablation(rows, n, summary):
    """Optimization study.
    - one_round: the full system stopped after debate round 1 (derived from the traces;
      a remaining tie goes to the first solver, as in the vote baseline).
    - always_critic: a separate run where the critic also reviews unanimous answers
      (results/always_critic), i.e. the early exit switched off.
    """
    order = ["algebra", "backward", "estimate"]
    titles = {"Algebraist": "algebra", "Backward Planner": "backward", "Estimator-Checker": "estimate"}
    k1 = calls1 = tok_dummy = 0
    for r in rows:
        tr = r["debate_trace"]
        ans = [e["answer"] for e in tr if e["type"] == "solve"]
        calls = 3
        if any(e["type"] == "critic" and e["round"] == 1 for e in tr):
            calls += 1
        for e in tr:
            if e["type"] == "revise" and e["round"] == 1:
                ans[order.index(titles[e["agent"]])] = e["after"]
                calls += 1
        groups = []
        for a in ans:
            if a is None:
                continue
            for g in groups:
                if _ok(a, g[0]):
                    g.append(a); break
            else:
                groups.append([a])
        groups.sort(key=len, reverse=True)
        final = ans[0] if (not groups or (len(groups) > 1 and len(groups[0]) == len(groups[1]))) else groups[0][0]
        k1 += _ok(final, r["gold"])
        calls1 += calls
    out = {
        "early_exit_2_rounds": {"accuracy": summary["systems"]["debate"]["accuracy"],
                                "api_calls": summary["systems"]["debate"]["api_calls"],
                                "total_tokens": summary["systems"]["debate"]["total_tokens"]},
        "early_exit_1_round": {"accuracy": k1 / n, "api_calls": calls1 / n, "total_tokens": None},
    }
    ac = ROOT / "results" / "always_critic" / "results.jsonl"
    if ac.exists():
        arows = {json.loads(l)["id"]: json.loads(l) for l in open(ac) if l.strip()}
        common = [r for r in rows if r["id"] in arows]
        if len(common) == n:
            a = [arows[r["id"]]["systems"]["debate"] for r in common]
            out["always_critic_2_rounds"] = {
                "accuracy": sum(x["correct"] for x in a) / n,
                "api_calls": sum(x["api_calls"] for x in a) / n,
                "total_tokens": sum(x["total_tokens"] for x in a) / n}
            out["always_critic_changed"] = [r["id"] for r in common
                                            if arows[r["id"]]["systems"]["debate"]["correct"]
                                            != r["systems"]["debate"]["correct"]]
    return out


def make_charts(summary, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    colors = ["#9AA5B1", "#5B8DB8", "#3D6FA3", "#D9822B"]
    S = summary["systems"]

    fig, ax = plt.subplots(figsize=(7, 4))
    accs = [S[s]["accuracy"] * 100 for s in SYSTEMS]
    err = [[accs[i] - S[s]["ci95"][0] * 100 for i, s in enumerate(SYSTEMS)],
           [S[s]["ci95"][1] * 100 - accs[i] for i, s in enumerate(SYSTEMS)]]
    bars = ax.bar([LABELS[s] for s in SYSTEMS], accs, color=colors, yerr=err, capsize=5,
                  error_kw={"elinewidth": 1, "ecolor": "#333"})
    for bar, a in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, 2, f"{a:.0f}%", ha="center",
                color="white", fontsize=11, fontweight="bold")
    ds = "GSM-Hard" if "hard" in summary["config"].get("data", "") else "GSM8K"
    ax.set_ylabel(f"Accuracy on {summary['n']} {ds} problems (%)")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Accuracy (error bars: 95% Wilson interval)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{run}_accuracy.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    offs = {"single": (8, -4), "cot": (0, -16), "vote": (0, -16), "debate": (-8, 8)}
    for s, col in zip(SYSTEMS, colors):
        ax.scatter(S[s]["total_tokens"], S[s]["accuracy"] * 100, s=120, color=col, zorder=3)
        ax.annotate(SHORT[s], (S[s]["total_tokens"], S[s]["accuracy"] * 100), ha={"single": "left", "cot": "center", "vote": "center", "debate": "right"}[s],
                    textcoords="offset points", xytext=offs[s], fontsize=8)
    ax.set_xscale("log")
    xs = [S[s]["total_tokens"] for s in SYSTEMS]
    ax.set_xlim(min(xs) / 1.6, max(xs) * 1.6)
    ax.set_xlabel("Average tokens per problem (log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Accuracy vs. cost", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{run}_cost.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
