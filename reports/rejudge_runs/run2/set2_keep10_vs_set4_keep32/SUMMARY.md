# run2 set2 keep10 vs set4 keep32 — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set2-keep10=52**, **sft-set4-keep32=49**, tie=59
- Winning score (AlpaGasus): **sft-set2-keep10=1.0188**, **sft-set4-keep32=0.9812**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 29 | 24 | 27 | 1.062 | 0.938 |
| koala | 7 | 11 | 9 | 0.852 | 1.148 |
| self-instruct | 7 | 9 | 11 | 0.926 | 1.074 |
| wizardlm | 9 | 5 | 12 | 1.154 | 0.846 |
