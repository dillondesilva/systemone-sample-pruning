# Paper suites pairwise overview (Koala-180 + WizardLM-218)

Models: Keep-10 (8.1k), Keep-32 (26k), Full Alpaca (52k)
Suites: `koala_alpagasus` (180), `wizardlm_alpagasus` (218)

| Comparison | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| `sft-set4-keep32` vs `sft-alpaca-full-52k` | 136 | 122 | 140 | 1.035 | 0.965 |
| `sft-set2-keep10` vs `sft-alpaca-full-52k` | 135 | 126 | 137 | 1.023 | 0.977 |
| `sft-set2-keep10` vs `sft-set4-keep32` | 126 | 133 | 139 | 0.982 | 1.018 |
