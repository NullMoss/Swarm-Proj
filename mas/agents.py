"""The agents. Each agent is a role (system prompt) plus a way of building its
request and parsing its reply. All of them share one LLM client.

Solver x3  : solve the problem, each with a different strategy, end with '#### N'.
Critic     : reads all current solutions and flags the first wrong step in each.
Solver.revise : a solver rewrites its solution after seeing the critique and its
               peers' solutions (this is the "debate" round).
Critic.judge  : breaks a tie between different final answers.
Aggregator : majority vote over the solvers' final answers (code, not an LLM).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .answer import extract_answer, fmt, same
from .llm import LLM, LLMResponse


@dataclass
class Call:
    """One model call, recorded for the cost accounting and the solve.py trace."""
    agent: str
    stage: str
    text: str
    prompt_tokens: int
    output_tokens: int
    thought_tokens: int
    total_tokens: int
    cached: bool

    @classmethod
    def of(cls, agent, stage, r: LLMResponse):
        return cls(agent, stage, r.text, r.prompt_tokens, r.output_tokens,
                   r.thought_tokens, r.total_tokens, r.cached)


FORMAT_RULE = ("Show your work as short numbered steps. On the very last line write the "
               "final answer as a plain number in the form '#### <number>' (no units, no commas).")

STRATEGIES = {
    "algebra": (
        "Algebraist",
        "You solve grade-school math word problems with algebra. Name each unknown "
        "quantity with a variable, write the equations the problem gives you, then solve "
        "them carefully step by step."),
    "backward": (
        "Backward Planner",
        "You solve grade-school math word problems by working backwards from the goal. "
        "First state exactly what the question asks for, then list which intermediate "
        "quantities you need to get it, then compute each one from the facts given."),
    "estimate": (
        "Estimator-Checker",
        "You solve grade-school math word problems by estimating first. Start with a quick "
        "rough estimate of the answer's size, then compute the exact answer step by step, "
        "then check the exact answer against your estimate and against every condition "
        "in the problem before you commit."),
}


@dataclass
class Solution:
    agent: str           # strategy key
    text: str
    answer: float | None
    history: list = field(default_factory=list)   # answers over rounds


class Solver:
    def __init__(self, llm: LLM, strategy: str, temperature: float = 0.3):
        self.llm = llm
        self.strategy = strategy
        self.title, self.role = STRATEGIES[strategy]
        self.temperature = temperature

    def solve(self, question: str) -> tuple[Solution, Call]:
        prompt = f"Problem:\n{question}\n\n{FORMAT_RULE}"
        r = self.llm.generate(prompt, system=self.role, temperature=self.temperature,
                              tag=f"solve:{self.strategy}")
        a = extract_answer(r.text)
        return Solution(self.strategy, r.text, a, [a]), Call.of(self.title, "solve", r)

    def revise(self, question: str, mine: Solution, critique: str,
               peers: list[Solution], round_no: int) -> tuple[Solution, Call]:
        peer_txt = "\n\n".join(
            f"--- {STRATEGIES[p.agent][0]} (answer {fmt(p.answer)}) ---\n{p.text}" for p in peers)
        prompt = (
            f"Problem:\n{question}\n\n"
            f"Your previous solution (answer {fmt(mine.answer)}):\n{mine.text}\n\n"
            f"A critic reviewed your solution and said:\n{critique}\n\n"
            f"Other solvers on your team wrote:\n{peer_txt}\n\n"
            "Re-check your work step by step using this feedback. The critic and your "
            "teammates can be wrong too: change your answer only if you find an actual "
            "error, and do not simply follow the majority. Then write your full corrected "
            f"(or confirmed) solution.\n\n{FORMAT_RULE}")
        r = self.llm.generate(prompt, system=self.role, temperature=self.temperature,
                              tag=f"revise{round_no}:{self.strategy}")
        a = extract_answer(r.text)
        new = Solution(self.strategy, r.text, a, mine.history + [a])
        return new, Call.of(self.title, f"revise (round {round_no})", r)


def _parse_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text or "", flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


class Critic:
    ROLE = ("You are a meticulous math teacher who checks students' solutions to "
            "grade-school word problems. Recompute every arithmetic step yourself and check "
            "that each step uses the problem's facts correctly. Be specific and brief.")

    def __init__(self, llm: LLM, temperature: float = 0.0):
        self.llm = llm
        self.temperature = temperature

    def review(self, question: str, sols: list[Solution], round_no: int):
        """Returns ({agent: {"verdict":..,"first_error":..}}, Call)."""
        labels = "ABCDEFGH"
        body = "\n\n".join(f"### Solution {labels[i]} (answer {fmt(s.answer)})\n{s.text}"
                           for i, s in enumerate(sols))
        prompt = (
            f"Problem:\n{question}\n\n{body}\n\n"
            "For each solution, decide whether its reasoning and final answer are correct. "
            "If a solution is wrong, quote or describe the FIRST wrong step and explain "
            "what it should be. Reply with JSON only, in this form:\n"
            '{"verdicts": [{"solution": "A", "verdict": "CORRECT" or "INCORRECT", '
            '"first_error": "<empty if correct>"}, ...]}')
        r = self.llm.generate(prompt, system=self.ROLE, temperature=self.temperature,
                              json_mode=True, tag=f"critic{round_no}")
        data = _parse_json(r.text) or {}
        out = {}
        for v in data.get("verdicts", []):
            lab = str(v.get("solution", "")).strip()[:1].upper()
            if lab in labels[:len(sols)]:
                i = labels.index(lab)
                out[sols[i].agent] = {
                    "verdict": str(v.get("verdict", "")).upper().strip(),
                    "first_error": str(v.get("first_error", "") or ""),
                }
        return out, Call.of("Critic", f"review (round {round_no})", r)

    def judge(self, question: str, candidates: list[Solution]):
        """Tie-break: pick the candidate the critic believes is correct."""
        labels = "ABCDEFGH"
        body = "\n\n".join(f"### Candidate {labels[i]} (answer {fmt(s.answer)})\n{s.text}"
                           for i, s in enumerate(candidates))
        prompt = (
            f"Problem:\n{question}\n\nThe team could not agree. Candidate solutions:\n\n{body}\n\n"
            "Check each candidate carefully and pick the one whose final answer is correct. "
            'Reply with JSON only: {"choice": "<letter>", "reason": "<one sentence>"}')
        r = self.llm.generate(prompt, system=self.ROLE, temperature=0.0, json_mode=True,
                              tag="judge")
        data = _parse_json(r.text) or {}
        lab = str(data.get("choice", "A")).strip()[:1].upper()
        i = labels.index(lab) if lab in labels[:len(candidates)] else 0
        return candidates[i], data.get("reason", ""), Call.of("Critic", "tie-break", r)


class Aggregator:
    """Majority vote over final answers. Returns (answer, is_tie, groups)."""

    @staticmethod
    def vote(sols: list[Solution]):
        groups: list[list[Solution]] = []
        for s in sols:
            if s.answer is None:
                continue
            for g in groups:
                if same(g[0].answer, s.answer):
                    g.append(s)
                    break
            else:
                groups.append([s])
        if not groups:
            return None, False, groups
        groups.sort(key=len, reverse=True)
        tie = len(groups) > 1 and len(groups[0]) == len(groups[1])
        return groups[0][0].answer, tie, groups

    @staticmethod
    def unanimous(sols: list[Solution]) -> bool:
        a, tie, groups = Aggregator.vote(sols)
        return len(groups) == 1 and len(groups[0]) == len(sols)
