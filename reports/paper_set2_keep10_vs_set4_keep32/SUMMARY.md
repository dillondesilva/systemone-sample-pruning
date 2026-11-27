# paper set2 keep10 vs set4 keep32 — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Suites: Koala-180 + WizardLM-218 (AlpaGasus paper)
- Aggregate N=398
- Wins: **sft-set2-keep10=126**, **sft-set4-keep32=133**, tie=139
- Winning score: **sft-set2-keep10=0.9824**, **sft-set4-keep32=1.0176**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| koala_alpagasus | 54 | 61 | 65 | 0.961 | 1.039 |
| wizardlm_alpagasus | 72 | 72 | 74 | 1.000 | 1.000 |
