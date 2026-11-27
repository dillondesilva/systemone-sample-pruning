# set2_keep10 vs AlpaGasus-9k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set2-keep10=57**, **sft-alpagasus-9k=50**, tie=53
- Winning score (AlpaGasus): **sft-set2-keep10=1.0437**, **sft-alpagasus-9k=0.9563**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 31 | 25 | 24 | 1.075 | 0.925 |
| koala | 11 | 8 | 8 | 1.111 | 0.889 |
| self-instruct | 7 | 8 | 12 | 0.963 | 1.037 |
| wizardlm | 8 | 9 | 9 | 0.962 | 1.038 |
