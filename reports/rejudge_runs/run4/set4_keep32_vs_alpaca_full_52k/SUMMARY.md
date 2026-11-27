# run4 set4 keep32 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set4-keep32=63**, **sft-alpaca-full-52k=47**, tie=50
- Winning score (AlpaGasus): **sft-set4-keep32=1.1000**, **sft-alpaca-full-52k=0.9000**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 31 | 23 | 26 | 1.100 | 0.900 |
| koala | 12 | 10 | 5 | 1.074 | 0.926 |
| self-instruct | 12 | 6 | 9 | 1.222 | 0.778 |
| wizardlm | 8 | 8 | 10 | 1.000 | 1.000 |
