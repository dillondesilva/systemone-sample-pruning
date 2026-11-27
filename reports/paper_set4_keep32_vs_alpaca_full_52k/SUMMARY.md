# paper set4 keep32 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Suites: Koala-180 + WizardLM-218 (AlpaGasus paper)
- Aggregate N=398
- Wins: **sft-set4-keep32=136**, **sft-alpaca-full-52k=122**, tie=140
- Winning score: **sft-set4-keep32=1.0352**, **sft-alpaca-full-52k=0.9648**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| koala_alpagasus | 59 | 60 | 61 | 0.994 | 1.006 |
| wizardlm_alpagasus | 77 | 62 | 79 | 1.069 | 0.931 |
