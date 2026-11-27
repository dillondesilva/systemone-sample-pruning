# run4 set2 keep10 vs alpaca full 52k — pairwise LLM judge

- Judge: `gpt-4o` (OpenAI, position-swapped)
- Base model: `NousResearch/Llama-2-7b-hf` + LoRA adapters
- Aggregate N=160
- Wins: **sft-set2-keep10=51**, **sft-alpaca-full-52k=54**, tie=55
- Winning score (AlpaGasus): **sft-set2-keep10=0.9812**, **sft-alpaca-full-52k=1.0188**

## Per suite

| Suite | Wins A | Wins B | Ties | Score A | Score B |
|---|---:|---:|---:|---:|---:|
| vicuna | 26 | 28 | 26 | 0.975 | 1.025 |
| koala | 10 | 8 | 9 | 1.074 | 0.926 |
| self-instruct | 11 | 10 | 6 | 1.037 | 0.963 |
| wizardlm | 4 | 8 | 14 | 0.846 | 1.154 |
