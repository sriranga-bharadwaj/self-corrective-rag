# Evaluating RAG Systems

A RAG system should be evaluated at two levels: retrieval and generation.

Retrieval metrics. Precision@k is the fraction of the top-k retrieved passages that are relevant to the question. Context recall measures whether the evidence needed for the reference answer appears among the retrieved passages. High recall with low precision means the right passage is present but buried in noise.

Generation metrics. Answer correctness compares the answer with reference facts. Groundedness, also called faithfulness, measures whether every claim in the answer is supported by the retrieved evidence. An answer can be correct but ungrounded if the model used its own memory instead of the passages. Citation coverage counts how many claims carry a citation that really supports them.

Abstention quality checks that the system declines to answer when the evidence is missing. Declining is the correct behaviour for a question whose answer is not in the sources.

Operational metrics include latency, reported as the median and the 95th percentile (P95), and token or API cost per query.

LLM-as-a-judge uses a strong model to grade outputs against a rubric. It scales well but has known biases. Position bias favours the option shown first. Verbosity bias favours longer answers. Self-enhancement bias favours text written by the judge model itself. Judge scores should therefore be spot-checked against human annotations.

A fair comparison uses a fixed question set, the same model and retrieval settings for every system, and a test split that is never used for prompt tuning.
