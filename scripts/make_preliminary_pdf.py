#!/usr/bin/env python3
"""One-page preliminary PDF for Cursor mobile export."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

OUT = Path("reports/preliminary_judge_run1.pdf")
ARTIFACT = Path("/opt/cursor/artifacts/preliminary_judge_run1.pdf")


class OnePager(FPDF):
    def footer(self) -> None:
        self.set_y(-10)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(110, 110, 110)
        self.cell(
            0,
            4,
            "Preliminary only (run 1/4). Three re-judges in flight for mean +/- over k=4.",
            align="C",
        )


def section_title(pdf: OnePager, text: str) -> None:
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(20, 40, 70)
    pdf.cell(0, 5.5, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(20, 40, 70)
    pdf.set_line_width(0.3)
    y = pdf.get_y()
    pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
    pdf.ln(1.5)
    pdf.set_text_color(30, 30, 30)


def body(pdf: OnePager, text: str, size: float = 8.2) -> None:
    pdf.set_font("Helvetica", "", size)
    pdf.multi_cell(0, 3.7, text)
    pdf.ln(0.8)


def main() -> None:
    pdf = OnePager(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(12, 10, 12)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(15, 30, 55)
    pdf.cell(0, 6, "AlpaGasus-style filtering with JEV/d1 - preliminary results", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(
        0,
        4,
        "Llama-2-7B LoRA SFT  |  gpt-4o pairwise judge (position-swapped)  |  Vicuna-80 + MT-Bench  |  N=160",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(1.5)

    section_title(pdf, "Why this experiment")
    body(
        pdf,
        "AlpaGasus (Chen et al., ICLR 2024) showed that a smaller, higher-quality instruction "
        "subset can beat training on all of Alpaca. We replace GPT-4 scoring with Liquid AI d1 "
        "(JEV-style decision model): calibrated utility probabilities, no generative reasoning. "
        "For each batch of 64 Alpaca examples we keep the top-k by d1 score (Keep-10 / Keep-32), "
        "then fine-tune with an identical recipe (lr=3e-4, 3 epochs) and compare against Full Alpaca.",
    )

    section_title(pdf, "Cost to statically filter Alpaca-52k (ballpark)")
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_fill_color(235, 240, 248)
    headers = ["Method", "What it does", "Est. cost", "Notes"]
    widths = [38, 70, 28, 44]
    for w, h in zip(widths, headers):
        pdf.cell(w, 4.2, h, border=0, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 7.2)
    rows = [
        (
            "d1 / JEV (ours)",
            "Stack-rank 813 batches of 64 on Modal T4s",
            "~$15-40",
            "Local GPU ~$0 API; parallel shards",
        ),
        (
            "GPT-5 per-sample",
            "Score each of 52k examples (AlpaGasus-style)",
            "~$60-120",
            "$1.25/$10 per 1M in/out; +reasoning",
        ),
        (
            "GPT-5 batch-rank",
            "Rank within each batch of 64 (813 calls)",
            "~$20-80",
            "Cheaper I/O; reasoning tokens dominate",
        ),
    ]
    fill = False
    for row in rows:
        pdf.set_fill_color(248, 248, 248)
        for w, cell in zip(widths, row):
            pdf.cell(w, 4.0, cell, border=0, fill=fill)
        pdf.ln()
        fill = not fill
    pdf.ln(0.6)
    body(
        pdf,
        "Takeaway: decision models are the cost argument - calibrated keep/drop without paying for "
        "frontier chain-of-thought on every sample. GPT-5 can still be a gold-standard filter for "
        "ablations; d1 is the scalable default for 52k+ corpora.",
        size=7.6,
    )

    section_title(pdf, "Preliminary pairwise results (run 1)")
    body(
        pdf,
        "Clearer names: Keep-10 = d1 top-10/64 (8.1k)  |  Keep-32 = d1 top-32/64 (26k)  |  "
        "Full Alpaca = unfiltered 52k. Winning score = (W-L)/N + 1 (AlpaGasus).",
        size=7.6,
    )

    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_fill_color(235, 240, 248)
    headers2 = ["Comparison", "Wins", "Ties", "Score A", "Score B", "Leader"]
    widths2 = [72, 28, 14, 18, 18, 30]
    for w, h in zip(widths2, headers2):
        pdf.cell(w, 4.2, h, border=0, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 7.4)
    result_rows = [
        ("Keep-32 (26k) vs Full Alpaca (52k)", "55 - 45", "60", "1.062", "0.938", "Keep-32"),
        ("Keep-10 (8.1k) vs Full Alpaca (52k)", "51 - 54", "55", "0.981", "1.019", "Full Alpaca"),
        ("Keep-10 (8.1k) vs Keep-32 (26k)", "46 - 50", "64", "0.975", "1.025", "Keep-32"),
    ]
    for i, row in enumerate(result_rows):
        pdf.set_fill_color(232, 245, 236) if row[-1] == "Keep-32" else pdf.set_fill_color(255, 255, 255)
        for w, cell in zip(widths2, row):
            style = "B" if (cell == "Keep-32" and w == widths2[-1]) else ""
            pdf.set_font("Helvetica", style, 7.4)
            pdf.cell(w, 4.2, cell, border=0, fill=(row[-1] == "Keep-32"))
        pdf.ln()
    pdf.ln(1.0)

    section_title(pdf, "Early read")
    body(
        pdf,
        "Keep-32 wins both of its head-to-heads: it beats Full Alpaca (+10 wins, score 1.062) and "
        "beats Keep-10 (score 1.025). Aggressive Keep-10 loses narrowly to Full Alpaca. Suggests a "
        "sweet spot - filter hard enough to drop low-utility noise, but not so hard that coverage collapses. "
        "Earlier: Keep-10 still beat the GPT-4-curated AlpaGasus-9k set (score 1.044 vs 0.956).",
        size=7.8,
    )
    body(
        pdf,
        "Next: three parallel gpt-4o re-judges on the same cached model answers (T=0.7) so we can "
        "report mean +/- winning score over k=4 runs.",
        size=7.6,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_bytes(OUT.read_bytes())
    print(f"Wrote {OUT} and {ARTIFACT}")


if __name__ == "__main__":
    main()
