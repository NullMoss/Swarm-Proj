"""Build the PDF report from the experiment results.

  python report/build_report.py --run main --author "Your Name"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mas.agents import STRATEGIES, Critic, FORMAT_RULE  # noqa: E402
from mas.answer import fmt  # noqa: E402

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10.5,
                      leading=14, spaceAfter=6)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.5, leading=10.5)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=9, leading=11, alignment=TA_CENTER,
                     textColor=colors.HexColor("#3E4C59"), spaceAfter=10)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=14,
                    spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1F2D3D"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
                    spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1F2D3D"))
TITLE = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=19,
                       leading=23, spaceAfter=6)
SUB = ParagraphStyle("sub", parent=BODY, alignment=TA_CENTER, fontSize=11, leading=15)
MONO = ParagraphStyle("mono", parent=BODY, fontName="Courier", fontSize=7.6, leading=9.5,
                      backColor=colors.HexColor("#F5F7FA"), borderPadding=4, spaceAfter=8)

P = lambda t, s=BODY: Paragraph(t, s)


def bullets(items, style=BODY):
    return [Paragraph(f"&bull;&nbsp; {t}", ParagraphStyle("b", parent=style, leftIndent=14,
                                                          firstLineIndent=-9, spaceAfter=3))
            for t in items]


def table(data, widths, header=True, font=9):
    t = Table(data, colWidths=widths, hAlign="CENTER")
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", font),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD2D9")),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F2D3D")),
               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font)]
    t.setStyle(TableStyle(st))
    return t


def cell(t, size=8.5):
    return Paragraph(t, ParagraphStyle("c", parent=BODY, fontName="Helvetica", fontSize=size,
                                       leading=size + 2, spaceAfter=0))


def hcell(t):
    return Paragraph(f"<b>{t}</b>", ParagraphStyle("hc", parent=BODY, fontName="Helvetica-Bold",
                                                   fontSize=8.5, leading=10, textColor=colors.white,
                                                   spaceAfter=0))


def img(path, width):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * ih / iw)


def load(run):
    d = ROOT / "results" / run
    summary = json.loads((d / "summary.json").read_text())
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(d / "results.jsonl") if l.strip()}
    return summary, rows


def example_block(r, title):
    """Render one problem's debate trace compactly."""
    out = [P(f"<b>{escape(title)}</b> (problem {r['id']}, correct answer {fmt(r['gold'])})", BODY),
           P(f"<i>{escape(r['question'])}</i>", SMALL)]
    lines = []
    for e in r["debate_trace"]:
        t = e["type"]
        if t == "solve":
            lines.append(f"<b>{e['agent']}</b> answers <b>{fmt(e['answer'])}</b>.")
        elif t == "critic":
            vs = "; ".join(f"{STRATEGIES[a][0]}: {v['verdict']}"
                           + (f" ({escape(v['first_error'][:220])})" if v['verdict'] != 'CORRECT'
                              and v['first_error'] else "")
                           for a, v in e["verdicts"].items())
            lines.append(f"<b>Critic (round {e['round']})</b>: {vs}")
        elif t == "revise":
            ch = "keeps" if e["before"] == e["after"] else "changes"
            lines.append(f"<b>{e['agent']}</b> revises and {ch} its answer: "
                         f"{fmt(e['before'])} &rarr; <b>{fmt(e['after'])}</b>.")
        elif t == "tiebreak":
            lines.append(f"<b>Critic tie-break</b> picks {fmt(e['chosen'])}: {escape(str(e['reason'])[:200])}")
        elif t == "final":
            lines.append(f"<b>Aggregator</b>: final answers {', '.join(fmt(a) for a in e['final_answers'])} "
                         f"&rarr; <b>{fmt(e['answer'])}</b>.")
    out += bullets(lines, SMALL)
    return KeepTogether(out)


def build(run, author, out_path, text):
    summary, rows = load(run)
    S, D, n = summary["systems"], summary["debate"], summary["n"]
    model = summary["config"].get("model", "?")
    pct = lambda s: f"{S[s]['accuracy']*100:.0f}%"

    story = []
    story += [Spacer(1, 0.3 * inch),
              P("Swarm: Solving Math Word Problems with a Team of Debating LLM Agents", TITLE),
              P(f"{escape(author)} (individual project; team leader and sole member)", SUB),
              P("CMPSC 448 Final Project &middot; December 4, 2026", SUB),
              P(f"Code: github.com/NullMoss/swarm-proj", SUB),
              Spacer(1, 0.15 * inch)]
    story.append(P("<b>Abstract.</b> " + text["abstract"].format(**text["vars"])))

    for sec in text["sections"]:
        story.append(P(sec["title"], H1))
        for item in sec["content"]:
            kind = item[0]
            if kind == "p":
                story.append(P(item[1].format(**text["vars"])))
            elif kind == "h2":
                story.append(P(item[1], H2))
            elif kind == "bullets":
                story += bullets([b.format(**text["vars"]) for b in item[1]])
            elif kind == "fig":
                story.append(KeepTogether([img(ROOT / item[1], item[2] * inch),
                                           P(item[3].format(**text["vars"]), CAP)]))
            elif kind == "agents_table":
                data = [["Agent", "Role and what it sees", "Output"]]
                for k, (title, role) in STRATEGIES.items():
                    data.append([cell(f"<b>Solver: {title}</b>"),
                                 cell(escape(role) + " Sees: the problem (round 1); its own "
                                      "solution, the critique, and its teammates' solutions (revision)."),
                                 cell("Numbered steps ending in <font face='Courier'>#### N</font>")])
                data.append([cell("<b>Critic</b>"),
                             cell("Checks every step of all current solutions at once; in a tie, "
                                  "judges which candidate is right."),
                             cell("JSON: verdict + first wrong step per solution; or a choice")])
                data.append([cell("<b>Aggregator</b> (code)"),
                             cell("Groups equal numeric answers and takes the majority."),
                             cell("Final answer, or a tie sent to the Critic")])
                story.append(table(data, [1.35 * inch, 3.9 * inch, 1.6 * inch]))
                story.append(P("Table 1. The agents. All agents use the same Gemini model; they "
                               "differ in role prompt and in the information they receive.", CAP))
            elif kind == "results_table":
                names = {"single": "Single agent, direct answer", "cot": "Single agent, chain-of-thought",
                         "vote": "3 solvers + majority vote (no debate)",
                         "debate": "<b>Full system: critic + debate</b>"}
                data = [[hcell(h) for h in ["System", "Accuracy", "95% CI", "API calls per problem", "Tokens per problem"]]]
                for s in ["single", "cot", "vote", "debate"]:
                    x = S[s]
                    data.append([cell(names[s], 9), f"{x['accuracy']*100:.0f}% ({x['correct']}/{n})",
                                 f"{x['ci95'][0]*100:.0f}-{x['ci95'][1]*100:.0f}%",
                                 f"{x['api_calls']:.2f}", f"{x['total_tokens']:,.0f}"])
                story.append(table(data, [2.5 * inch, 1.1 * inch, 0.9 * inch, 1.1 * inch, 1.1 * inch]))
                story.append(P(f"Table 2. Main results on {n} GSM8K test problems ({escape(model)}). "
                               "Tokens include prompt, output and any hidden thinking tokens.", CAP))
            elif kind == "debate_table":
                data = [["Statistic", "Value"],
                        ["Problems where all 3 solvers agreed in round 1 (critic skipped)",
                         f"{D['unanimous_first_round']} / {n}"],
                        ["... of which the unanimous answer was wrong", f"{D['unanimous_but_wrong']}"],
                        ["Problems that entered debate (critic ran)", f"{D['problems_with_critic']}"],
                        ["Average debate rounds used (when debating)", f"{D['avg_rounds_when_debating']:.2f}"],
                        ["Critic 'INCORRECT' flags (round 1) / flags that were truly wrong",
                         f"{D['critic_flags']} / {D['critic_flags_that_were_really_wrong']}"],
                        ["Wrong round-1 solutions the critic called CORRECT", f"{D['critic_missed_wrong_solutions']}"],
                        ["Revisions that changed a wrong answer to right", f"{D['revisions_wrong_to_right']}"],
                        ["Revisions that changed a right answer to wrong", f"{D['revisions_right_to_wrong']}"],
                        ["Tie-breaks decided by the critic", f"{D['tie_breaks']}"],
                        ["Problems fixed by debate (vote wrong, debate right)", f"{len(D['fixed_by_debate'])}"],
                        ["Problems broken by debate (vote right, debate wrong)", f"{len(D['broken_by_debate'])}"],
                        ["McNemar exact p, debate vs. vote / debate vs. CoT",
                         f"{D['mcnemar_debate_vs_vote_p']:.3f} / {D['mcnemar_debate_vs_cot_p']:.3f}"]]
                data = [[cell(a, 9), b] for a, b in data[1:]]
                data.insert(0, ["Statistic", "Value"])
                story.append(table(data, [5.0 * inch, 1.4 * inch]))
                story.append(P("Table 3. What happened inside the debate.", CAP))
            elif kind == "ablation_table":
                A = summary["ablation"]
                names = [("early_exit_2_rounds", "<b>Default</b>: early exit on consensus, up to 2 debate rounds"),
                         ("early_exit_1_round", "Early exit, at most 1 debate round (derived from traces)"),
                         ("always_critic_2_rounds", "No early exit: critic reviews every problem, up to 2 rounds")]
                data = [[hcell(h) for h in ["Variant", "Accuracy", "API calls per problem", "Tokens per problem"]]]
                for k, label in names:
                    if k in A:
                        x = A[k]
                        data.append([cell(label, 9), f"{x['accuracy']*100:.0f}%", f"{x['api_calls']:.2f}",
                                     "n/a" if x["total_tokens"] is None else f"{x['total_tokens']:,.0f}"])
                story.append(table(data, [3.8 * inch, 0.8 * inch, 1.05 * inch, 1.05 * inch]))
                story.append(P("Table 4. Optimization ablation: what the consensus early exit and the round "
                               "limit buy, on the same 100 problems.", CAP))
            elif kind == "examples":
                ids = item[1]
                for i, (pid, title) in enumerate(ids):
                    if pid in rows:
                        story.append(example_block(rows[pid], title))
                        story.append(Spacer(1, 6))
            elif kind == "prompts":
                story.append(P("Solver system prompts:", H2))
                for k, (title, role) in STRATEGIES.items():
                    story.append(P(escape(f"[{title}] {role}"), MONO))
                story.append(P(escape(f"Solver user prompt: Problem: <question> {FORMAT_RULE}"), MONO))
                story.append(P("Critic system prompt:", H2))
                story.append(P(escape(Critic.ROLE), MONO))
                story.append(P("Critic user prompt (abridged):", H2))
                story.append(P(escape("Problem: <question> ### Solution A (answer N) <text> ... For each "
                                      "solution, decide whether its reasoning and final answer are correct. "
                                      "If a solution is wrong, quote or describe the FIRST wrong step and "
                                      "explain what it should be. Reply with JSON only: {\"verdicts\": "
                                      "[{\"solution\": \"A\", \"verdict\": \"CORRECT\" or \"INCORRECT\", "
                                      "\"first_error\": ...}]}"), MONO))
            elif kind == "pagebreak":
                story.append(PageBreak())

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#7B8794"))
        canvas.drawRightString(letter[0] - 0.8 * inch, 0.5 * inch, f"{doc.page}")
        canvas.drawString(0.8 * inch, 0.5 * inch, "CMPSC 448 Final Project: Swarm")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out_path), pagesize=letter, leftMargin=0.85 * inch,
                            rightMargin=0.85 * inch, topMargin=0.75 * inch, bottomMargin=0.8 * inch,
                            title="Swarm: Multi-Agent Math Solver", author=author)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--author", default="Author Name")
    ap.add_argument("--out", default=str(ROOT / "report" / "report.pdf"))
    args = ap.parse_args()
    from report_text import make_text  # noqa: E402
    summary, rows = load(args.run)
    build(args.run, args.author, args.out, make_text(summary, rows, args.run))
