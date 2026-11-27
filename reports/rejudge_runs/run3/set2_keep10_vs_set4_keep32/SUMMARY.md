# run3 set2 keep10 vs set4 keep32 — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set2-keep10=53**, **sft-set4-keep32=55**, tie=52
- Winning score (AlpaGasus): **sft-set2-keep10=0.9875**, **sft-set4-keep32=1.0125**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 29 | 29 | 22 | 1.000 | 1.000 |
| koala | 7 | 10 | 10 | 0.889 | 1.111 |
| self-instruct | 7 | 10 | 10 | 0.889 | 1.111 |
| wizardlm | 10 | 6 | 10 | 1.154 | 0.846 |
