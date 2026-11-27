# run4 set2 keep10 vs set4 keep32 — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set2-keep10=53**, **sft-set4-keep32=51**, tie=56
- Winning score (AlpaGasus): **sft-set2-keep10=1.0125**, **sft-set4-keep32=0.9875**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 31 | 24 | 25 | 1.087 | 0.912 |
| koala | 7 | 12 | 8 | 0.815 | 1.185 |
| self-instruct | 7 | 9 | 11 | 0.926 | 1.074 |
| wizardlm | 8 | 6 | 12 | 1.077 | 0.923 |
