# The RAG Deep Dive: Tracing the Evolution of Search — Part 1

> Understanding the history of information retrieval, from early keyword matching to the algorithms still used in RAG today.

| ← [Previous: Table of Contents](../README.md) | [Table of Contents](../README.md) | [Next: Part 2 →](part-2-semantic-search.md) |

---
![Part 1: Tracing the Evolution of Search](../assets/images/part-1/part-1-mainimage.webp)

## Unpacking the World of RAG

A lot of AI engineers have worked with RAG, and many people who use AI
in their daily work have heard about it too.

But where did RAG come from? How did it evolve into all the techniques
and advanced architectures that we are using today? What do terms like
BM25, TF-IDF, chunking, vector embeddings, hybrid RAG, reranking, and
many others actually mean?

In this article, and the next ones in this series, I plan to answer
these questions. Together, we will cover the basics of RAG, from its
core concepts to its different types and architectures.

## Before AI: The Library Era of Information Retrieval

RAG stands for “retrieval-augmented generation”. It's the technique used
by AI to pull facts from grounded sources.

But how did information retrieval start?

Decades ago, if you wanted to retrieve information, you went to a
library filled with books, research papers, technical reports, and other
documents. If you needed to research a specific subject, you had to
search through the whole collection to see which documents were the most
relevant and useful.

For example, say you are researching cognitive science. You want to know
why our minds naturally default to whatever feels familiar and
effortless, and avoid the heavy mental strain that requires analyzing
and double-checking sources. You pull several cognitive science books,
articles, and papers from the shelves:

- **Highly relevant:** *Thinking, Fast and Slow* by Daniel Kahneman.
  This directly answers your question by breaking down how our brains
  rely on fast, automatic thinking versus slow, effortful analysis.

- **Relevant:** *How the Mind Works* by Steven Pinker. This gives you
  useful background on human cognition and decision-making, even though
  it covers a much broader scope than just mental shortcuts.

- **Less relevant:** *The Language Instinct* by Steven Pinker. While it
  still falls under cognitive science, it focuses on how humans acquire
  and use language, so it won't really help you answer your specific
  question.

But how do you actually locate those specific books in a massive
collection? I remember going to the library as a child. There were broad
categories, and inside those categories, books were alphabetized by the
authors' names. Libraries even had a search system called the Dewey
Decimal Classification (remember that?), where every subject was
assigned a specific number range.

At its core, this is what Information Retrieval is all about.
Information Retrieval is the process of finding relevant information
from large collections of documents in response to a user's query. Its
primary purpose is to identify and retrieve relevant documents, rather
than generate answers or create new information.

## Early Retrieval Methods Before RAG

Once information moved from physical bookshelves to computers, humans
could no longer organize every document by hand. Suddenly, we had
digital libraries, massive legal databases, and the early internet. We
needed algorithms to do the heavy lifting.

These algorithms powered everything from everyday website search bars to
the early information retrieval systems built by engineers. The
interesting part is that each new method was designed to fix the
limitations of the one before it. What were these algorithms and how did
these methods work?

### **The Inverted Index** 

Before any of these search methods could work quickly, engineers needed
a way to organize digital text. They built The Inverted Index. Think of
it like the index at the back of a textbook. Instead of scanning every
single book from start to finish, the system kept a list of every word
and pointed directly to where it appeared.

For example, say we have four books (simplified down to one short line
each):

![Part 1 Image 1 Table1 Books](../assets/images/part-1/part-1-image-1-table1-books.png)

![Part 1 Image 2 Table2 Inverted Index](../assets/images/part-1/part-1-image-2-table2-inverted-index.png)

**Boolean Retrieval**

Once the inverted index was in place, it powered Boolean Retrieval. This
was one of the first retrieval methods, using simple boolean logic (AND,
OR, and NOT) to match exact keywords. Let's take a look at how it works
with our four books:

![Part 1 Image 3 Table3 Boolean Examples](../assets/images/part-1/part-1-image-3-table3-boolean-examples.png)

Boolean Retrieval was fast and simple, which made it great for early
databases. However, it had one major flaw: it could not rank which books
were the most relevant. Every match was treated equally, whether the
keyword appeared once on the last page or fifty times throughout the
entire book.

### **TF-IDF (Term Frequency-Inverse Document Frequency)**

Imagine searching for "bias" and "intuition" and getting 500 cognitive
science papers back. Some mention both words once in passing, while
*Thinking, Fast and Slow* discusses them for hundreds of pages. Should
they all be considered equally relevant? Of course not.

To fix this, researchers began assigning numerical scores to documents
so systems could rank them by relevance. They did this using **Vector
Space Models** (a way of turning text into numbers) and a scoring method
called **TF-IDF**.

TF-IDF ranks documents by balancing two simple ideas:

- **Term Frequency (TF):** How often a word appears in a single
  document. If "intuition" appears 50 times in a book, that book is
  likely very relevant to your search.

- **Inverse Document Frequency (IDF):** How rare that word is across the
  entire collection. Common words like "the" or "and" appear in every
  book, so they get a very low score. Even a word like "brain" might be
  too common in a cognitive science library. Rare, specific words like
  "bias" or "intuition" carry much more weight.

By combining these two scores, the system could finally push the most
relevant books to the top of your search results.

However, TF-IDF still had a couple of flaws. Longer books naturally
contained more words, which could unfairly boost their scores, and
repeating a keyword 100 times didn't necessarily make a document twice
as relevant as one that mentioned it 50 times.

### **BM25 (Best Matching 25)**

To fix these exact problems, researchers developed **BM25 (Best Matching
25)** through work on probabilistic information retrieval, originally
tied to the Okapi retrieval system (an early experimental search engine
built by researchers in the 1980s and 1990s). It quickly became one of
the most influential lexical, or exact-word, ranking methods in history.

In fact, you will still encounter BM25 in modern search engines and RAG
systems today. Because it focuses on exact keyword matching, it excels
at finding specific terms like product SKUs, error codes, and catalog
numbers, where modern AI retrieval can sometimes miss the mark.

So how is it different from TF-IDF? BM25 builds on the exact same
foundation, but it upgrades the scoring process in two important ways:

- **Term frequency saturation:** Imagine two books. One mentions
  "intuition" twice, and another mentions it 30 times. Does the second
  book really deserve 15 times the relevance score? No. Mentioning a
  term more often is a good sign, but the benefit of each extra mention
  should level off. BM25 uses a saturation limit so repeating a word
  over and over eventually stops boosting the score.

- **Document length:** A 500-page book will naturally repeat a keyword
  more often than a two-page article. Unlike basic TF-IDF, BM25 adjusts
  for document length so longer books do not get an unfair advantage
  over shorter, more focused ones.

With BM25, keyword search became fast, smart, and reliable. However, all
of these early methods still shared one massive limitation: they only
matched exact words, not actual meaning.

### Where the Retrieval Journey Leads Next

Back to our cognitive science example.

Imagine you search for "mental shortcuts," but *Thinking, Fast and Slow*
uses the words "heuristics" or "intuition" instead. Even with a smart
algorithm like BM25, the system might completely miss the exact page you
need. This is the vocabulary mismatch problem. Lexical search is great
at matching exact spelling, but it has no idea what the words actually
mean.

Still, this journey from physical library shelves to the Inverted Index,
Boolean Retrieval, TF-IDF, and BM25 laid the entire foundation for
modern search.

Understanding how these lexical methods work is essential, because tools
like BM25 are still actively used alongside AI in modern Hybrid RAG
systems today.

So how did engineers finally teach computers to understand human meaning
instead of just matching keywords?

In Part 2 of this series, we’ll explore how AI solved this problem with
semantic search, vector embeddings, and cosine similarity, and see how
information retrieval finally merged with large language models to give
us RAG.


> 📖 **Read the original article on Substack:** [The RAG Deep Dive — Part 1: Tracing the Evolution of Search](https://sgflyinghigherai.substack.com/p/the-rag-deep-dive-tracing-the-evolution)
---

| ← [Previous: Table of Contents](../README.md) | [Table of Contents](../README.md) | [Next: Part 2 →](part-2-semantic-search.md) |

*Flying Higher AI · Sahar*
