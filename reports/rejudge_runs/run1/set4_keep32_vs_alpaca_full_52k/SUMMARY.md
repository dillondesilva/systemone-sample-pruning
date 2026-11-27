# set4 keep32 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set4-keep32=55**, **sft-alpaca-full-52k=45**, tie=60
- Winning score (AlpaGasus): **sft-set4-keep32=1.0625**, **sft-alpaca-full-52k=0.9375**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 24 | 21 | 35 | 1.038 | 0.963 |
| koala | 11 | 10 | 6 | 1.037 | 0.963 |
| self-instruct | 12 | 7 | 8 | 1.185 | 0.815 |
| wizardlm | 8 | 7 | 11 | 1.038 | 0.962 |
