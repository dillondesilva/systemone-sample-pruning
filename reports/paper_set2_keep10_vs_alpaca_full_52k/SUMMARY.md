# paper set2 keep10 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Suites: Koala-180 + WizardLM-218 (AlpaGasus paper)
- Aggregate N=398
- Wins: **sft-set2-keep10=135**, **sft-alpaca-full-52k=126**, tie=137
- Winning score: **sft-set2-keep10=1.0226**, **sft-alpaca-full-52k=0.9774**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| koala_alpagasus | 57 | 64 | 59 | 0.961 | 1.039 |
| wizardlm_alpagasus | 78 | 62 | 78 | 1.073 | 0.927 |
