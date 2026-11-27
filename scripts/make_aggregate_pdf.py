#!/usr/bin/env python3
"""One-page k=4 aggregate PDF for mobile export."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

OUT = Path("reports/aggregate_judge_k4.pdf")
ARTIFACT = Path("/opt/cursor/artifacts/aggregate_judge_k4.pdf")
PNG = Path("/opt/cursor/artifacts/aggregate_judge_k4.png")


class OnePager(FPDF):
    def footer(self) -> None:
        self.set_y(-10)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(110, 110, 110)
        self.cell(
            0,
            4,
            "Mean +/- std over k=4 gpt-4o judges (run1 T=0; runs 2-4 T=0.7 on cached answers).",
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


def body(pdf: OnePager, text: str, size: float = 8.0) -> None:
    pdf.set_font("Helvetica", "", size)
    pdf.multi_cell(0, 3.6, text)
    pdf.ln(0.6)


def main() -> None:
    pdf = OnePager(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(12, 10, 12)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 13.5)
    pdf.set_text_color(15, 30, 55)
    pdf.cell(0, 6, "JEV/d1 filtering - judge results averaged over k=4", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(
        0,
        4,
        "Llama-2-7B LoRA  |  gpt-4o pairwise (position-swapped)  |  Vicuna-80 + MT-Bench  |  N=160",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(1.2)

    section_title(pdf, "Motivation + filter cost")
    body(
        pdf,
        "AlpaGasus: quality > quantity for instruction tuning. We swap GPT-4 scoring for Liquid AI d1 "
        "(JEV-style decision model) - calibrated utility probs, no generative reasoning - then keep "
        "top-k per batch of 64. Cost to filter Alpaca-52k (ballpark): d1/JEV ~$15-40 Modal T4 "
        "(~$0 API locally); GPT-5 per-sample ~$60-120; GPT-5 batch-rank ~$20-80 (reasoning dominates).",
    )

    section_title(pdf, "Mean +/- std winning score over k=4 runs")
    body(
        pdf,
        "Names: Keep-10 = d1 top-10/64 (8.1k)  |  Keep-32 = d1 top-32/64 (26k)  |  Full Alpaca = 52k. "
        "Score = (W-L)/N + 1.",
        size=7.5,
    )

    pdf.set_font("Helvetica", "B", 7.4)
    pdf.set_fill_color(235, 240, 248)
    headers = ["Comparison", "Score A mean+/-std", "Score B", "Mean wins A-B-T", "Leader"]
    widths = [62, 38, 28, 32, 20]
    for w, h in zip(widths, headers):
        pdf.cell(w, 4.2, h, border=0, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 7.3)
    rows = [
        ("Keep-32 (26k) vs Full (52k)", "1.080 +/- 0.016", "0.920", "59.8-47.0-53.2", "Keep-32"),
        ("Keep-10 (8.1k) vs Full (52k)", "0.981 +/- 0.015", "1.019", "51.8-54.8-53.5", "Full"),
        ("Keep-10 vs Keep-32", "0.998 +/- 0.021", "1.002", "51.0-51.2-57.8", "~tie"),
    ]
    for row in rows:
        fill = row[-1] == "Keep-32"
        pdf.set_fill_color(232, 245, 236)
        for w, cell in zip(widths, row):
            pdf.set_font("Helvetica", "B" if cell == "Keep-32" else "", 7.3)
            pdf.cell(w, 4.2, cell, border=0, fill=fill)
        pdf.ln()
    pdf.ln(1.0)

    section_title(pdf, "Per-run scores (A side)")
    pdf.set_font("Helvetica", "B", 7.3)
    pdf.set_fill_color(235, 240, 248)
    headers2 = ["Comparison", "Run1", "Run2", "Run3", "Run4"]
    widths2 = [70, 25, 25, 25, 25]
    for w, h in zip(widths2, headers2):
        pdf.cell(w, 4.0, h, border=0, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 7.3)
    for row in [
        ("Keep-32 vs Full", "1.0625", "1.0750", "1.0813", "1.1000"),
        ("Keep-10 vs Full", "0.9812", "0.9625", "1.0000", "0.9812"),
        ("Keep-10 vs Keep-32", "0.9750", "1.0188", "0.9875", "1.0125"),
    ]:
        for w, cell in zip(widths2, row):
            pdf.cell(w, 4.0, cell, border=0)
        pdf.ln()
    pdf.ln(1.2)

    section_title(pdf, "Readout")
    body(
        pdf,
        "Keep-32 is the robust winner vs Full Alpaca across all 4 judges (mean 1.080 +/- 0.016). "
        "Keep-10 stays near parity with Full (slight Full edge) and is statistically tied with Keep-32 "
        "after averaging. Mild d1 curation (32/64 -> 26k) is the sweet spot: drop low-utility noise "
        "without collapsing coverage. Decision-model filtering remains ~2-5x cheaper than GPT-5 "
        "per-sample scoring at this scale.",
        size=7.8,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_bytes(OUT.read_bytes())

    import pymupdf

    doc = pymupdf.open(str(OUT))
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5), alpha=False)
    PNG.write_bytes(pix.tobytes("png"))
    Path("reports/aggregate_judge_k4.png").write_bytes(PNG.read_bytes())
    print(f"Wrote {OUT}, {ARTIFACT}, {PNG}")


if __name__ == "__main__":
    main()
