# Report: deepseek_v32_openrouter

Accuracy = success rate. Avg = per episode (mean ± std over runs); Total = summed over all episodes and runs. Tokens = prompt + completion over every LLM call (counted as set by `tokenizer` in each run's config.json). Paper columns are the VBL paper's Qwen3.5-9B numbers.

| Method | Env | Runs | Episodes | Accuracy (%) | Paper (%) | Avg tokens | Total tokens | Avg steps | Total steps |
|---|---|---|---|---|---|---|---|---|---|
| nothinking | alfworld | 1 | 134 | 85.82 | 69.4 | 32,872 | 4,404,865 | 19.50 | 2,613 |
| react | alfworld | 1 | 134 | 92.54 | 81.34 | 41,857 | 5,608,890 | 20.44 | 2,739 |
| reflact | alfworld | 1 | 134 | 96.27 | 86.57 | 31,078 | 4,164,405 | 14.85 | 1,990 |
| vbl | alfworld | 1 | 134 | 90.30 | 87.31 | 58,665 | 7,861,078 | 17.25 | 2,312 |

**Grand total (all cases, all runs): 22,039,238 tokens, 9,654 steps**
