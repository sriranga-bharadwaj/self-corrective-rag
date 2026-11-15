# Chunking and Embeddings

Chunking is the step that splits long documents into smaller passages before indexing. Fixed-size chunking cuts the text every N words or tokens. Sentence-level chunking keeps whole sentences together. Semantic chunking starts a new chunk when the topic changes, measured by a drop in similarity between neighbouring sentences.

Chunk overlap repeats the last part of one chunk at the start of the next. Overlap prevents a fact from being cut in half at a chunk boundary. Chunks that are too large dilute the relevant sentence with unrelated text and waste context tokens. Chunks that are too small lose the surrounding context needed to understand them.

An embedding model maps text to a fixed-length vector so that texts with similar meaning lie close together. The model all-MiniLM-L6-v2 from the sentence-transformers library produces 384-dimensional vectors and is small enough to run on a laptop CPU. Similarity is usually measured with cosine similarity. When vectors are normalised to unit length, cosine similarity equals the inner product.

A vector store keeps the embeddings and answers nearest-neighbour queries. FAISS is a similarity-search library from Facebook AI Research. Its IndexFlatIP index performs exact inner-product search without any approximation. ChromaDB is an open-source vector database that stores embeddings together with document metadata. Keeping metadata such as document title, page number and URL with every chunk is what makes source citations possible later.
