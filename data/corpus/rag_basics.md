# Retrieval-Augmented Generation Basics

Retrieval-Augmented Generation (RAG) combines a language model with an external document collection. The model's weights are called parametric memory. The document index is called non-parametric memory. RAG was introduced by Lewis et al. in 2020. Their system paired a BART sequence-to-sequence generator with a Dense Passage Retrieval (DPR) retriever over a Wikipedia index.

A standard RAG pipeline has four steps. First, documents are split into chunks and each chunk is turned into an embedding vector. Second, the user question is embedded with the same model. Third, the retriever returns the top-k chunks whose vectors are closest to the question vector. Fourth, the chunks are placed in the prompt and the language model writes an answer from them.

RAG helps when the answer depends on facts the model was never trained on, such as private documents or recent events. It also lets the answer point to its sources, which makes checking easier. Updating knowledge only needs a new index, not retraining.

The main weakness is that the generator trusts whatever is retrieved. If the retrieved chunks are irrelevant, incomplete or out of date, a standard pipeline still produces a fluent answer, and that answer may be wrong. Similarity between vectors does not guarantee that a passage actually answers the question.

Dense Passage Retrieval, published by Karpukhin et al. in 2020, uses two BERT encoders, one for questions and one for passages, and ranks passages by the inner product of the two vectors.
