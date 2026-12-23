# The RAG Deep Dive: Ingestion, Chunking, and Retrieval — Part 3

> Breaking down the core engineering mechanisms of RAG, from data ingestion and chunking to vector databases and multi-stage retrieval.

| ← [Previous: Part 2](part-2-semantic-search.md) | [Table of Contents](../README.md) | [Next: Part 4 →](part-4-naive-to-advanced-rag.md) |

---
![Part 3: Ingestion, Embeddings & Retrieval](../assets/images/part-3/part-3-mainimage.png)
## How RAG Actually Works

In Part 1, we discussed the evolution of information retrieval and the
birth of inverted indexes, TF-IDF, and BM25. In Part 2, we learned about
semantic search, vector space models, and cosine similarity, as well as
the basic RAG architecture.

Now that we understand the foundations of RAG, let's dig into how the
system actually works.

How do we prepare our documents, turn them into numerical embeddings,
and retrieve them? How does a RAG system find the right information to
reply to our query? In this article, I'll explain the engineering
mechanisms involved in a RAG architecture.

## Preparing Data: The Ingestion Phase

Before we can start the retrieval process, we first need to **"ingest"**
our information.

Ingestion is the process of preparing raw data for retrieval. It
involves extracting, parsing, cleaning, and structuring the information,
splitting it into chunks, converting those chunks into numerical vectors
(embeddings), and storing them in a searchable database.

Our data can be documents such as Word files, PDF files, and websites.
With the multimodal embedding models available today, such as
EmbeddingGemma2 and Mistral Multimodal Embed, we can ingest audio,
images, and videos as well.

For text data, the ingestion system first needs to extract the text, and
it might need OCR (Optical Character Recognition) in the case of text
from images or scanned PDFs. Then the text has to be parsed, meaning the
headings, paragraphs, tables, and other structural elements have to be
identified. Next, the data has to be cleaned, and unwanted content such
as repeated headers, broken characters, or duplicated text has to be
removed so it does not interfere with retrieval.

Therefore, it's important to have good quality content. Say you upload a
document with a lot of broken sentences or duplicated text. Your
ingested data will be based on faulty information and retrieved
incorrectly. This follows the classic Garbage In, Garbage Out (GIGO)
principle, which means that flawed input can lead to flawed output. RAG
does not fix bad input. It will just retrieve what was ingested.

![Part 3 Image 1 Ingestion Pipeline Overview](../assets/images/part-3/part-3-image-1-ingestion-pipeline-overview.png)

In our ingestion phase, another important rule is that our data
structure and context have to be preserved, from the order of the text
to the relationship between pieces of information. Otherwise, the
retrieved data will not make sense or have the original context required
to answer the queries.

Ingestion is just good preparation of our data. The better the input,
the better the output.

## Chunking: Breaking Down the Data

Now, let's see how ingestion is accomplished. Since our goal is
information retrieval, it's important to ingest the data in a way that
captures its context. For example, if we ingest a large 500-page book as
one vector, mostly the main themes will be stored, and the relevant
details will get buried. Also, a very large document might exceed an
embedding model's input token limit. On top of that, sending smaller,
targeted pieces of text to the LLM instead of entire documents keeps the
system fast and reduces processing costs.

So what's the solution? We break down documents into smaller parts
called **"chunks"**.

A chunk is just a small piece of a document, maybe a paragraph or a few
sentences, that is converted into a vector embedding.

There are several types of chunking methods that can be combined or
customized. Some of the main types are:

- **Fixed-size chunking:** Splits text by a set number of tokens or
  characters, optionally overlapping chunks so context isn't cut off at
  the edges.

- **Sentence-based and paragraph-based chunking:** Breaks text along
  sentence or paragraph boundaries using punctuation rules or NLP
  (Natural Language Processing) tools.

- **Semantic chunking:** Groups text by meaning, splitting where
  embedding similarity drops or clustering similar segments together.

In deciding your chunking strategy, you should consider the amount of
text per chunk and the chunk overlap. Chunk overlap is the shared text
between two consecutive chunks. A portion from the previous chunk is
included in the next chunk so concepts don't lose their meaning and
continuity is preserved.

![Part 3 Image 2 Chunking Methods Comparison](../assets/images/part-3/part-3-image-2-chunking-methods-comparison.png)

![Part 3 Image 3 Chunking Methods Overview All Ten](../assets/images/part-3/part-3-image-3-chunking-methods-overview-all-ten.png)

## Embedding Models: Turning Text into Numbers

Now, our chunks need to be converted into numerical embeddings, or
vectors. How are these vectors created, and what do all those numbers
actually represent?

This is where we use embedding models.

Embedding models are neural networks trained to convert text into
numerical representations called **embeddings**. They turn our data into
vectors that can be "understood" by computers in terms of their meaning.
The values are not usually meaningful on their own; their pattern allows
the system to compare texts mathematically.

The chunks are mapped into vectors that contain hundreds or thousands of
numbers that capture the patterns and relationships in the text.

When our chunks are converted to vectors, each number in the vector
represents one dimension. Depending on the embedding model, we might
have 384, 768, 1,536, or even 3,072 dimensions. These numbers define the
coordinates of the text in a high-dimensional space, where the overall
pattern of values represents its meaning.

Higher-dimensional vectors can capture more representational detail, but
they also require more storage and computational resources. The quality
of the embedding model and how well it performs for our particular task
matter much more than the number of dimensions alone.

![Part 3 Image 4 Embedding Model Text To Vectors](../assets/images/part-3/part-3-image-4-embedding-model-text-to-vectors.png)

Before we move on to where our embeddings are stored, there is one
important factor to keep in mind. When we map our data into an embedding
space, we must use the exact same model for the user queries during
retrieval. Because each embedding model creates its own unique vector
space, vectors from two different models cannot be compared accurately.
It would be like asking a question in Spanish and trying to match it
against a library of answers written in German: the two systems simply
don't share the same "language" or coordinate system.

So we now see that in addition to our data, the user query must also be
embedded using that same model. Now that we understand how our chunks
are turned into vectors, the next step is figuring out where to store
them.

## Storing the Vectors: Inside a Vector Database

So now we have our chunks, all converted into numerical embeddings, or
vectors. We might have thousands or millions of vectors. Where do we
store these vectors? In vector databases.

Before the birth of vector databases, we had our traditional relational
databases.

Traditional relational databases were designed primarily to organize
structured data into tables of rows and columns, making them
particularly useful for queries based on defined attributes and
relationships. Vector databases, on the other hand, are optimized for
storing high-dimensional vectors and retrieving similar items based on
their mathematical distance or similarity.

![Part 3 Image 5 Vector Database Vs Relational Database](../assets/images/part-3/part-3-image-5-vector-database-vs-relational-database.png)

In vector databases, we record each chunk in this format:

![Part 3 Image 6 Sample Stored Chunk Returns Policy](../assets/images/part-3/part-3-image-6-sample-stored-chunk-returns-policy.png)

The chunk's embedding, original text, and metadata are stored in our
vector databases. Some examples of vector databases include Qdrant,
Pinecone, Weaviate, and Chroma.

## Inside the Search Pipeline 

Once we have ingested our data and converted our chunks into vectors, we
need to look at how to retrieve them effectively.

We learned about lexical search and semantic search in our previous
articles. But how can we get the best outcome? Some queries will get
better results with exact word matches, while others will work better
with meaning-based retrieval. And how can we guide the search to go
straight to the relevant chunks rather than searching the entire corpus?
(**Corpus** is the term used for the entire collection of documents or
data we are searching through.)

Here are the main techniques we can use, in the order they typically
happen in a RAG pipeline, to get the best retrieval results:

### **Metadata Filtering** 

Metadata filtering uses attributes attached to each chunk, such as
document type, category, author, or date, to narrow the search to
relevant subsets of the data. Depending on the retrieval architecture,
these filters can be applied before or during the search process.

The metadata filter acts like a gatekeeper. For example, if you're doing
information retrieval on a refund request, the system can first filter
for refund-related chunks, and then search within them for your specific
query.

![Part 3 Image 7 Metadata Filtering Gatekeeper](../assets/images/part-3/part-3-image-7-metadata-filtering-gatekeeper.png)

**Hybrid Search**

Once the search space is narrowed down, we run the actual search. In
hybrid search, we combine lexical search (BM25) with semantic search
(dense retrieval). For the semantic search part, RAG systems typically
use a **bi-encoder** embedding model, which encodes the query and each
document chunk separately into vectors. Because the document vectors are
pre-calculated and stored in the database ahead of time, bi-encoders
make this initial search very fast, even across large collections.

The user's query is processed by both retrieval methods, and each method
produces its own ranked list of results. These results are then combined
into a unified ranking using one of two common approaches:

- **Reciprocal Rank Fusion (RRF):** Because BM25 and semantic search use
  completely different scoring scales, you can't just add their raw
  scores together. Instead, RRF looks only at each chunk's rank (1st,
  2nd, 3rd, and so on) in each list and rewards chunks that appear near
  the top of both. For example, if Chunk A is ranked \#1 by BM25 and \#3
  by semantic search, while Chunk B is ranked \#2 by BM25 and \#10 by
  semantic search, RRF will place Chunk A at the top of the final list
  because it performed strongly in both searches.

- **Weighted Score Fusion (Linear Combination):** Instead of ignoring
  raw scores like RRF does, this method first normalizes the scores from
  both BM25 and semantic search onto the same scale (usually between 0
  and 1). Then, it applies custom weights based on your use case before
  adding them together. For example, you might give semantic search a
  70% weight and lexical search a 30% weight for broad conceptual
  questions, or give lexical search a heavier weight if users frequently
  search for exact product codes or legal terms.

![Part 3 Image 8 Hybrid Search Fusion Flow](../assets/images/part-3/part-3-image-8-hybrid-search-fusion-flow.png)

**Reranking**

Even after metadata filtering and hybrid search, the top results might
still include chunks that are only loosely related to the user's
question. This is where reranking comes in as a final quality check.
Reranking typically uses a **cross-encoder** model. Unlike a bi-encoder,
a cross-encoder takes the user's query and a candidate chunk together as
one combined input, reading them side by side to directly score their
relevance. Because it examines the exact relationship between the query
and each chunk, it is much more accurate, though too slow to run on your
entire database. Running it only on the top candidates from hybrid
search gives you the best of both worlds: speed and precision.

A simple rule of thumb is to retrieve two to three times more chunks
than you actually need. For example, if you want to pass the top five
chunks to the LLM, you might first retrieve 10 to 15 candidates and let
the reranker narrow them down to the best five.

In general, to get the best results, you will need to carefully plan the
architecture of your RAG system, and often use multi-stage pipelines
that combine several of these techniques together.

Keep in mind that every layer you add to the retrieval pipeline comes
with a trade-off. Techniques like hybrid search and reranking can
noticeably improve accuracy, but they also add extra latency, compute,
and cost. In practice, it is usually best to start with a simple
baseline (e.g., vector-based RAG) and only add extra layers if they
considerably improve the baseline and when your use case truly needs
them.

![Part 3 Image 9 Reranking Cross Encoder Flow](../assets/images/part-3/part-3-image-9-reranking-cross-encoder-flow.png)

## What's Next: Exploring RAG Architectures

Up to here, we learned the main terms and core engineering mechanisms of
a RAG pipeline.

In our next part, we’ll explore the different types of RAG from Naive
RAG to advanced and modular RAG, including approaches such as GraphRAG,
and see how they are applied in real-world systems.

> 📖 **Read the original article on Substack:** [The RAG Deep Dive — Part 3: Ingestion, Chunking & Retrieval](https://sgflyinghigherai.substack.com/p/the-rag-deep-dive-ingestion-chunking)
---

| ← [Previous: Part 2](part-2-semantic-search.md) | [Table of Contents](../README.md) | [Next: Part 4 →](part-4-naive-to-advanced-rag.md) |

*Flying Higher AI · Sahar*
