# Corrective RAG and Self-RAG

Corrective Retrieval-Augmented Generation (CRAG) was proposed by Yan et al. in 2024. It adds a lightweight retrieval evaluator between retrieval and generation. In the paper the evaluator is a fine-tuned T5-large model that gives each retrieved document a confidence score for the question.

The score triggers one of three actions. Correct means at least one document is clearly relevant, so the documents are refined and used. Incorrect means all documents are irrelevant, so they are discarded and a web search is run instead. Ambiguous means the evaluator is unsure, so refined local knowledge and web search results are combined.

Knowledge refinement in CRAG uses a decompose-then-recompose method. Each document is split into small knowledge strips, irrelevant strips are filtered out, and the remaining strips are joined again. Before web search, the question is rewritten into a keyword-style query.

Self-RAG, proposed by Asai et al., takes a different approach. A single language model is trained to emit special reflection tokens. The Retrieve token decides whether retrieval is needed. The ISREL token judges whether a passage is relevant, ISSUP judges whether the answer is supported by the passage, and ISUSE judges overall usefulness.

The practical difference is that Self-RAG needs a specially trained generator, while CRAG is plug-and-play and can be added around an existing RAG pipeline.
