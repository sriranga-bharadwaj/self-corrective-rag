# Core Prompting Techniques

Zero-shot prompting gives the model only an instruction and no solved examples. Few-shot prompting adds a small number of input-output examples to the prompt so the model can copy the pattern and the output format.

Chain-of-Thought (CoT) prompting asks the model to write intermediate reasoning steps before the final answer. It was introduced by Wei et al. in 2022 and improves accuracy on arithmetic and multi-step reasoning tasks. A common zero-shot version simply appends the phrase "Let's think step by step".

Self-consistency, proposed by Wang et al. in 2022, samples several reasoning paths for the same question at a non-zero temperature and returns the answer chosen by majority vote. It trades extra cost for higher reliability.

ReAct, proposed by Yao et al. in 2022, interleaves three kinds of steps: Thought, Action and Observation. The model reasons, calls a tool such as a search engine, reads the result and continues. ReAct is the basis of many tool-using agents.

Structured output prompting asks for a fixed format such as JSON and states the exact keys. The application should parse and validate the output and retry a limited number of times when validation fails, instead of trusting the model blindly.

Temperature controls randomness. A temperature of 0 makes the output close to deterministic, which is preferred for evaluation and for classification-style prompts.
