# run3 set2 keep10 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set2-keep10=54**, **sft-alpaca-full-52k=54**, tie=52
- Winning score (AlpaGasus): **sft-set2-keep10=1.0000**, **sft-alpaca-full-52k=1.0000**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 27 | 28 | 25 | 0.988 | 1.012 |
| koala | 11 | 8 | 8 | 1.111 | 0.889 |
| self-instruct | 10 | 10 | 7 | 1.000 | 1.000 |
| wizardlm | 6 | 8 | 12 | 0.923 | 1.077 |
