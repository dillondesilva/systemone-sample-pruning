# run2 set4 keep32 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set4-keep32=60**, **sft-alpaca-full-52k=48**, tie=52
- Winning score (AlpaGasus): **sft-set4-keep32=1.0750**, **sft-alpaca-full-52k=0.9250**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 27 | 25 | 28 | 1.025 | 0.975 |
| koala | 12 | 9 | 6 | 1.111 | 0.889 |
| self-instruct | 14 | 7 | 6 | 1.259 | 0.741 |
| wizardlm | 7 | 7 | 12 | 1.000 | 1.000 |
