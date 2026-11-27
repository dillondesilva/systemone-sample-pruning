# run2 set2 keep10 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set2-keep10=51**, **sft-alpaca-full-52k=57**, tie=52
- Winning score (AlpaGasus): **sft-set2-keep10=0.9625**, **sft-alpaca-full-52k=1.0375**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 25 | 31 | 24 | 0.925 | 1.075 |
| koala | 11 | 8 | 8 | 1.111 | 0.889 |
| self-instruct | 11 | 9 | 7 | 1.074 | 0.926 |
| wizardlm | 4 | 9 | 13 | 0.808 | 1.192 |
