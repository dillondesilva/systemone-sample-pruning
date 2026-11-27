# set2 keep10 vs set4 keep32 — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set2-keep10=46**, **sft-set4-keep32=50**, tie=64
- Winning score (AlpaGasus): **sft-set2-keep10=0.9750**, **sft-set4-keep32=1.0250**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 27 | 27 | 26 | 1.000 | 1.000 |
| koala | 6 | 9 | 12 | 0.889 | 1.111 |
| self-instruct | 7 | 9 | 11 | 0.926 | 1.074 |
| wizardlm | 6 | 5 | 15 | 1.038 | 0.962 |
