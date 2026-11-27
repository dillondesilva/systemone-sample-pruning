# run3 set4 keep32 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set4-keep32=61**, **sft-alpaca-full-52k=48**, tie=51
- Winning score (AlpaGasus): **sft-set4-keep32=1.0813**, **sft-alpaca-full-52k=0.9187**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 30 | 24 | 26 | 1.075 | 0.925 |
| koala | 11 | 9 | 7 | 1.074 | 0.926 |
| self-instruct | 12 | 7 | 8 | 1.185 | 0.815 |
| wizardlm | 8 | 8 | 10 | 1.000 | 1.000 |
