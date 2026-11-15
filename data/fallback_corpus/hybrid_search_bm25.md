# Hybrid Search and BM25

BM25, also known as Okapi BM25, is a sparse keyword ranking function. It scores a document by the query terms it contains, weighted by inverse document frequency. It has two parameters. The parameter k1, usually between 1.2 and 2.0, controls term-frequency saturation, so repeating a word many times gives diminishing returns. The parameter b, usually 0.75, controls document-length normalisation.

Dense retrieval matches meaning and handles paraphrases well, but it can miss exact identifiers such as error codes, product numbers and rare names. BM25 is strong on exact terms and weak on synonyms. Hybrid search runs both retrievers and merges the results.

Reciprocal Rank Fusion (RRF) is a common way to merge ranked lists. Each document receives a score equal to the sum of 1 / (k + rank) over the lists in which it appears, where k is a constant that is commonly set to 60. RRF needs only ranks, so the raw scores of the two retrievers do not have to be on the same scale.

A cross-encoder reranker can be applied after fusion. It reads the query and passage together and gives a more accurate relevance score, at a higher compute cost.
