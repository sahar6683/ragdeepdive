# The RAG Deep Dive: From Keywords to Meaning — Part 2

> Exploring vector space models, dense retrieval, and how semantic search teams up with LLMs to form RAG.

| ← [Previous: Part 1](part-1-evolution-of-search.md) | [Table of Contents](../README.md) | [Next: Part 3 →](part-3-ingestion-and-retrieval.md) |

---
![Part 2: From Keywords to Meaning](../assets/images/part-2/part-2-mainimage.png)

## When Keyword Search Falls Short

In the [<u>first part of our
series</u>](https://sgflyinghigherai.substack.com/p/the-rag-deep-dive-tracing-the-evolution),
we explored the history of information retrieval. We learned how keyword
matching started, covering the inverted index, boolean retrieval,
TF-IDF, and BM25.

But these tools and methods were not enough. BM25 was well suited for
lexical terms, but not for semantic search.

Why is semantic search important?

Say in a book like *Thinking, Fast and Slow*, we search for "mental
shortcuts." The book uses the words "heuristics" or "intuition," which
are semantically aligned with our search term but would not be caught by
a lexical search algorithm. Or say you are searching for the method we
use to communicate with our minds in *How the Mind Works*. In the book,
the term "mentalese" is used, so if you rely on BM25, you will never get
the desired results.

To solve this, engineers had to revisit the **vector space models** we
briefly introduced in Part 1, shifting from counting exact words to
mapping actual meaning.

## Turning Text into Numbers: Vector Space Models

So what are **vector space models** and why are they important?

A vector space model is a way of representing both documents and search
queries as mathematical vectors (lists of numbers). For example, look at
our book collection below.

![Part 2 Image 1 Document Vectors Bag Of Words](../assets/images/part-2/part-2-image-1-document-vectors-bag-of-words.png)

In this simplified example, our vocabulary consists of just four words:
Thinking, Language, Memory, and Mind.

Each book is turned into a vector of four numbers, where a 1 means the
word appears in the book and a 0 means it does not. (In a real system
like TF-IDF, these numbers would be weighted scores instead of simple 1s
and 0s, but the core idea is the same.)

But why is representing documents as vectors so useful?

This is because computers cannot read words the way humans do, but they
are very good at performing mathematical operations. Once your documents
and your search query are both represented as vectors, the computer can
mathematically measure how similar they are to one another. The most
common way to measure this similarity is a method called **cosine
similarity**.

## Measuring Relevance with Cosine Similarity

Once your documents and queries are turned into vectors, you need a
reliable way to compare them. That is where cosine similarity comes in.

Instead of measuring the straight-line distance between two vectors,
cosine similarity measures the cosine of the angle between them (between
-1 and 1).

This is especially useful in search because it focuses on direction
rather than length. A 3-word search query and a 500-page book have
completely different sizes, but if they are about the same topic, their
vectors will point in a very similar direction.

Here is how the scoring works:

- If two vectors point in almost the same direction, their cosine
  similarity is close to **1** (high similarity).

- If they are perpendicular (90 degrees apart), their similarity is
  **0** (no overlap).

- If they point in opposite directions, their similarity is **-1**
  (completely opposite).

![Part 2 Image 2 Cosine Similarity Explained](../assets/images/part-2/part-2-image-2-cosine-similarity-explained.png)

Now imagine searching for a specific query in our library. Because your
query is also represented as a vector, the system can compare it against
every book vector and rank the results from highest to lowest cosine
similarity.

However, there is still one major catch. If we build these vectors by
simply counting exact words (like our 1s and 0s example above), we are
right back to our vocabulary mismatch problem. A query for "mental
shortcuts" and a book about "heuristics" will share zero exact words,
giving them a cosine similarity of 0.

To truly unlock semantic search, we need a way to create vectors that
represent *meaning* instead of just word counts. This is where neural
retrieval (also known as dense retrieval) and vector embeddings change
the game.

## How Dense Retrieval Understands Meaning

So how does neural retrieval solve this vocabulary mismatch problem?

The key difference is that instead of simply counting words, neural
retrieval models learn to represent the meaning of text. They do this
using a technology called **neural embeddings**. An embedding is a
numerical representation of a piece of text. It converts words,
sentences, or even entire passages into a vector containing hundreds or
thousands of numbers.

In our earlier example, each dimension in the vector represented a
single word. With neural embeddings, the vector is generated by a
trained neural network, and those numbers represent deeper patterns and
aspects of meaning instead of exact words. These neural models are
trained on massive amounts of data, allowing them to learn relationships
between words and concepts in different contexts. This is how dense
retrieval makes sense of text and can "understand" it.

So in our book examples, say we search for "mental shortcuts." That
exact lexical term might not appear in *Thinking, Fast and Slow*, but a
*neural retrieval model* can recognize the semantic relationship between
your query and concepts like "heuristics" in the relevant document.

The way it works is simple: it converts both the search query and the
document passage into embeddings (those meaning-based vectors), and then
compares them using a metric such as cosine similarity.

This is how information retrieval shifts from classic lexical search to
true semantic search.

**Why do we call semantic searches dense retrieval and lexical searches
sparse retrieval?**

- **Sparse Vectors (Mostly Zeros):** In traditional keyword-based vector
  space models, every single word in your entire vocabulary gets its own
  slot in the vector. If your vocabulary has 50,000 words, your vector
  has 50,000 slots. Since a single sentence or paragraph only uses a
  tiny fraction of those words, 99% of the vector is just 0s (like \[0,
  0, 1, 0, 0, 0...\]). The data is spread out, or sparse.

- **Dense Vectors (Packed with Values):** With neural embeddings, the
  vector is much shorter (usually a few hundred or a few thousand
  slots), and almost every single slot is filled with a meaningful,
  non-zero decimal number (like \[0.24, -0.81, 0.55...\]). The
  information is tightly packed together, or dense.

![Part 2 Image 3 Rag Dense Retrieval Flow](../assets/images/part-2/part-2-image-3-rag-dense-retrieval-flow.png)

## The Limitations of Dense Retrieval

But what are the limitations of dense retrieval?

Even though dense retrieval is a huge upgrade, it has a few important
trade-offs. For example, in cases where we need exact matches (such as
product codes, serial numbers, etc.), our BM25 formula will outperform
it because embedding models focus on general meaning.

Another trade-off is that dense retrieval requires a lot more resources.
Running text through a neural network and comparing thousands (or
millions) of high-dimensional vectors takes much more computing power
than classic keyword search.

Finally, embedding models have a strict limit on how much text they can
process at once. Even if you could squeeze an entire 500-page book like
*Thinking, Fast and Slow* into one single vector, you wouldn't want to.
That one vector would only capture the broad, general topic of the whole
book (like "psychology and decision-making"). So if someone searches for
a specific detail buried in chapter 12, such as "anchoring bias," that
specific meaning gets lost in the mix, and the search might miss it
completely.

This is why in advanced RAG pipelines, you will need to either combine
different search methods or carefully plan the pipeline stage by stage.

## Putting It All Together: Introducing RAG

Up to here, we have learned how computers can retrieve information from
large collections of data, using either exact keyword matching or
semantic search. If you ask a question like, "Why do humans rely on
mental shortcuts when making decisions?", your retrieval system might
find three relevant passages from *Thinking, Fast and Slow*, or return
sections discussing heuristics, intuition, and cognitive biases.
However, retrieval alone won't explain how these concepts connect or
formulate a coherent reply.

This is where LLMs come in.

Retrieval systems find the relevant information we need from our
external knowledge source, and LLMs use that retrieved information to
generate a clear, human-friendly response.

This is the central idea behind RAG. The term RAG (retrieval-augmented
generation) was coined in 2020 [<u>in a paper by Patrick
Lewis</u>](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)
and his colleagues, introducing a framework that combines a dense
retriever with a generative language model to ground responses in
external knowledge.

In the next part of this series, we will discuss the concepts required
to build a reliable RAG system. This involves several important
engineering decisions, such as preparing documents (ingestion),
chunking, choosing embedding models, and storing our vectors.

![Part 2 Image 4 Rag Process Steps](../assets/images/part-2/part-2-image-4-rag-process-steps.png)

> 📖 **Read the original article on Substack:** [The RAG Deep Dive — Part 2: Unlocking Semantic Search](https://sgflyinghigherai.substack.com/p/the-rag-deep-dive-unlocking-semantic)
---

| ← [Previous: Part 1](part-1-evolution-of-search.md) | [Table of Contents](../README.md) | [Next: Part 3 →](part-3-ingestion-and-retrieval.md) |

*Flying Higher AI · Sahar*
