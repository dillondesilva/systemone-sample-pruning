# Pairwise judge aggregate (k=4)

Models: **Keep-10 (8.1k)** · **Keep-32 (26k)** · **Full Alpaca (52k)**

- Run 1: generation + judge at T=0 (preliminary)
- Runs 2–4: re-judge cached answers at T=0.7 (parallel)
- Metric: AlpaGasus winning score `(W−L)/N + 1`, N=160, gpt-4o position-swapped

## Mean ± std over k=4

| Comparison | Score A (mean±std) | Score B (mean±std) | Mean wins A–B–T | Leader (mean) |
|---|---|---|---|---|
| Keep-32 (26k) vs Full Alpaca (52k) | **1.0797±0.0156** | 0.9203±0.0156 | 59.8–47.0–53.2 | Keep-32 (26k) |
| Keep-10 (8.1k) vs Full Alpaca (52k) | **0.9812±0.0153** | 1.0188±0.0153 | 51.8–54.8–53.5 | Full Alpaca (52k) |
| Keep-10 (8.1k) vs Keep-32 (26k) | **0.9984±0.0207** | 1.0016±0.0207 | 51.0–51.2–57.8 | Keep-32 (26k) |

## Per-run winning scores (A)

| Comparison | Run1 | Run2 | Run3 | Run4 |
|---|---:|---:|---:|---:|
| Keep-32 (26k) vs Full Alpaca (52k) | 1.0625 | 1.0750 | 1.0813 | 1.1000 |
| Keep-10 (8.1k) vs Full Alpaca (52k) | 0.9812 | 0.9625 | 1.0000 | 0.9812 |
| Keep-10 (8.1k) vs Keep-32 (26k) | 0.9750 | 1.0188 | 0.9875 | 1.0125 |

## Takeaways

- **Keep-32 vs Full**: mean score **1.080±0.016** — Keep-32 consistently ahead across all 4 runs.
- **Keep-10 vs Full**: mean score **0.981±0.015** — near parity / slight Full edge.
- **Keep-10 vs Keep-32**: mean score Keep-10 **0.998±0.021** — close; run1 favored Keep-32, later runs mixed.

