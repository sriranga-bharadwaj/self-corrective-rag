# Prompt Compression with LLMLingua

Prompt compression shortens a long prompt before it is sent to a large model, which lowers latency and API cost.

LLMLingua was published by Microsoft Research in 2023. It uses a small language model, such as GPT-2 small or LLaMA-7B, to measure the perplexity of each token. Tokens with low perplexity are predictable, carry little information and are removed. A budget controller assigns different compression ratios to the instruction, the demonstrations and the question. The authors report up to 20x compression with only a small loss in task performance.

LLMLingua-2 treats compression as token classification. An encoder model, XLM-RoBERTa-large, labels every token as keep or drop. It was trained on data distilled from GPT-4 and is considerably faster than the original method.

The compression ratio is the original token count divided by the compressed token count. Higher ratios save more cost but eventually remove information the task needs, so accuracy must be benchmarked at each ratio.
