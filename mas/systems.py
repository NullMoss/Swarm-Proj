"""The four systems compared in the experiments.

  single : one agent, asked for the answer directly (no reasoning)
  cot    : one agent with step-by-step (chain-of-thought) prompting
  vote   : 3 solver agents with different strategies + majority vote, no debate
  debate : full system: 3 solvers -> critic -> revisions (up to N rounds) -> vote,
           with the critic breaking ties

`vote` and `debate` share the solvers' first-round outputs, so the comparison
between them isolates exactly what the critic + debate rounds add.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .agents import Aggregator, Call, Critic, Solution, Solver, FORMAT_RULE
from .answer import extract_answer, fmt, same
from .llm import LLM

GENERIC_ROLE = "You are a helpful assistant that solves grade-school math word problems."


@dataclass
class SystemResult:
    system: str
    answer: float | None
    calls: list[Call] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)   # human-readable events for solve.py

    def cost(self):
        return {
            "api_calls": len(self.calls),
            "prompt_tokens": sum(c.prompt_tokens for c in self.calls),
            "output_tokens": sum(c.output_tokens + c.thought_tokens for c in self.calls),
            "total_tokens": sum(c.total_tokens for c in self.calls),
        }


def run_single(llm: LLM, question: str) -> SystemResult:
    prompt = (f"Problem:\n{question}\n\nGive only the final answer, with no explanation, "
              "in the form '#### <number>'.")
    r = llm.generate(prompt, system=GENERIC_ROLE, temperature=0.3, tag="single")
    c = Call.of("Single agent", "answer", r)
    return SystemResult("single", extract_answer(r.text), [c])


def run_cot(llm: LLM, question: str) -> SystemResult:
    prompt = f"Problem:\n{question}\n\nLet's think step by step. {FORMAT_RULE}"
    r = llm.generate(prompt, system=GENERIC_ROLE, temperature=0.3, tag="cot")
    c = Call.of("Single agent (CoT)", "answer", r)
    return SystemResult("cot", extract_answer(r.text), [c])


class MultiAgentSolver:
    def __init__(self, llm: LLM, max_rounds: int = 2, critic_on_consensus: bool = False,
                 strategies=("algebra", "backward", "estimate")):
        self.llm = llm
        self.solvers = [Solver(llm, s) for s in strategies]
        self.critic = Critic(llm)
        self.max_rounds = max_rounds
        self.critic_on_consensus = critic_on_consensus

    def initial(self, question):
        sols, calls = [], []
        for s in self.solvers:
            sol, c = s.solve(question)
            sols.append(sol)
            calls.append(c)
        return sols, calls

    def run(self, question: str, on_event=None):
        """Returns (vote_result, debate_result)."""
        emit = on_event or (lambda e: None)
        trace = []

        def log(e):
            trace.append(e)
            emit(e)

        sols, calls = self.initial(question)
        for s, c in zip(sols, calls):
            log({"type": "solve", "agent": c.agent, "answer": s.answer, "text": s.text})

        # ---- Baseline: plain majority vote (ties -> first solver, the Algebraist)
        v_ans, v_tie, _ = Aggregator.vote(sols)
        if v_tie:
            v_ans = sols[0].answer
        vote = SystemResult("vote", v_ans, list(calls), list(trace))

        # ---- Full system: critic + debate rounds
        all_calls = list(calls)
        stop_reason = "max rounds reached"
        for rnd in range(1, self.max_rounds + 1):
            unanimous = Aggregator.unanimous(sols)
            if unanimous and not self.critic_on_consensus:
                stop_reason = "all solvers agree (early exit, critic skipped)"
                break
            verdicts, c = self.critic.review(question, sols, rnd)
            all_calls.append(c)
            log({"type": "critic", "round": rnd, "verdicts": verdicts})

            plurality, tie, groups = Aggregator.vote(sols)
            majority_exists = groups and len(groups[0]) > 1 and not tie
            to_revise = []
            for s in sols:
                flagged = verdicts.get(s.agent, {}).get("verdict") == "INCORRECT"
                minority = (not unanimous) and (not majority_exists or not same(s.answer, plurality))
                if flagged or minority:
                    to_revise.append(s)
            if not to_revise:
                stop_reason = "critic approved the agreed answer"
                break

            new_sols = []
            for solver, s in zip(self.solvers, sols):
                if s in to_revise:
                    v = verdicts.get(s.agent, {})
                    critique = (f"Verdict: {v.get('verdict', 'UNKNOWN')}. "
                                f"{v.get('first_error', '')}").strip()
                    if not v:
                        critique = "No specific error found, but your answer disagrees with the majority."
                    peers = [p for p in sols if p is not s]
                    ns, c = solver.revise(question, s, critique, peers, rnd)
                    all_calls.append(c)
                    log({"type": "revise", "round": rnd, "agent": solver.title,
                         "before": s.answer, "after": ns.answer, "text": ns.text})
                    new_sols.append(ns)
                else:
                    new_sols.append(s)
            sols = new_sols
            if Aggregator.unanimous(sols) and rnd < self.max_rounds and not self.critic_on_consensus:
                stop_reason = "solvers reached agreement after revision"
                break

        d_ans, d_tie, groups = Aggregator.vote(sols)
        if d_tie:
            reps = [g[0] for g in groups if len(g) == len(groups[0])]
            chosen, reason, c = self.critic.judge(question, reps)
            all_calls.append(c)
            d_ans = chosen.answer
            log({"type": "tiebreak", "candidates": [r.answer for r in reps],
                 "chosen": d_ans, "reason": reason})
        log({"type": "final", "answer": d_ans, "stop_reason": stop_reason,
             "final_answers": [s.answer for s in sols]})
        debate = SystemResult("debate", d_ans, all_calls, trace)
        return vote, debate
