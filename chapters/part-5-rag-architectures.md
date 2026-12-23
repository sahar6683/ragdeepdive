# The RAG Deep Dive: Designing the Right RAG Architecture — Part 5

> Exploring Modular RAG, Agentic RAG, GraphRAG, and Multimodal RAG to choose the right architecture for your problem.

| ← [Previous: Part 4](part-4-naive-to-advanced-rag.md) | [Table of Contents](../README.md) | [Back to Table of Contents →](../README.md) |

---
![Part 5: Modern RAG Architectures](../assets/images/part-5/part-5-mainimage.png)
## Moving Beyond the Standard RAG Pipeline

In the previous part of *The RAG Deep Dive*, we discussed the
progression from Naive RAG to Advanced RAG. We learned about the three
stages of Advanced RAG: pre-retrieval, retrieval, and post-retrieval.

However, in RAG systems, there are no fixed rules where following a
checklist guarantees success. Optimizing a standard pipeline only takes
you so far. Depending on your goal, you need to choose the architecture
that best fits your problem.

In this article, we'll explore how to design more flexible and
sophisticated RAG architectures, and how each one changes the way your
RAG system operates.

## Modular RAG: Moving From Fixed Pipelines to Flexible Components

In Part 4, we learned how advanced RAG can improve the individual steps
of our RAG pipeline. Like how we can rewrite our query or use methods
such as query decomposition and HyDE in the pre-retrieval stage. Or how
in the retrieval stage, we can use iterative retrieval, multi-queries,
or multi-hop retrieval. And in the post-retrieval stage, we can optimize
results with reranking, deduplication, context compression and grounding
checks.

With advanced RAG, we made our pipeline effective, accurate and
reliable. Advanced RAG follows a mostly guided path, and optimizes the
traditional RAG workflow, whereas **modular RAG** gives us the
flexibility to combine different capabilities and components according
to the problem we're trying to solve. They are not competing approaches
and can be combined to work together.

But what exactly is modular RAG?

It's the architecture that breaks the pipeline into independent modules
or components. Each module has a specific responsibility and we can
connect, replace, combine or bypass modules depending on our needs.

How can this optimize our results? Depending on the query and task,
we'll use the modules as necessary.

For example, a simple question might go directly to a retrieval module
and then to generation. But a complex question might first go through
query decomposition, then multiple retrieval modules, then reranking and
generation modules. Or a query requiring answers from several sources
might first be routed to a vector database, a knowledge graph, or both.

So you see advanced RAG and modular RAG are interlinked and can work
together, and they are not necessarily two competing architectures. It's
as if we're making a car. In the car analogy, advanced RAG will improve
the engine, the tires, the brakes, whereas in modular RAG, the car is
designed so the components can be replaced, rearranged or configured for
maximum optimization.

Advanced RAG focuses on improving performance, while modular RAG focuses
on flexibility.

So now we've learned how we can design flexible building blocks. But who
decides which modules are to be used and in what order? What if a module
falls short? A static modular pipeline might fail to provide the correct
results, so how can this be fixed?

In order to unlock the power of our modular RAG, we'll need to provide
our system with the means to make decisions and the tools to do this.

![Part 5 Image 1 Modular Rag Orchestrator Diagram](../assets/images/part-5/part-5-image-1-modular-rag-orchestrator-diagram.png)

## Agentic RAG: Adding Decision-Making and Autonomy

**Agentic RAG** introduces decision-making and autonomy into our RAG
process. In this architecture, agents can decide when to search, which
tools to use, which database to query, and whether the results are good
enough before generating an answer. Retrieval becomes an iterative loop
of planning, checking, and re-querying rather than following a fixed
pipeline.

The main problem agentic RAG solves is handling tasks that involve
multiple reasoning or retrieval steps, several information sources, and
the evaluation of whether retrieved information is sufficient. It allows
the system to repeat certain steps, change its retrieval strategy, and
break down complex tasks into smaller ones.

Here's a corporate example of how an agentic RAG system might help:

A manager asks: "Can we afford to hire five additional employees next
quarter, considering our current budget, projected revenue and existing
commitments?"

An agentic RAG system might:

1\. Break the question into smaller tasks.

2\. Retrieve current financial records from a database.

3\. Search company documents for existing commitments.

4\. Retrieve revenue forecasts.

5\. Compare the information.

6\. Identify missing data and retrieve it if necessary.

7\. Generate a recommendation with supporting evidence.

In this example, the agent decides which steps are necessary rather than
following one fixed retrieval sequence. The agent uses an LLM for
planning and decision-making, and is provided with tools to interact
with databases, APIs, and retrieval systems, along with an orchestration
mechanism to manage the RAG workflow.

![Part 5 Image 2 Agentic Rag Loop](../assets/images/part-5/part-5-image-2-agentic-rag-loop.png)

One component that is often added to agentic RAG is **agentic memory**
(though agentic memory frameworks deserve their own special series of
articles). As the agent interacts with its environment, it can record
its experiences, such as episodic memories of what kinds of commands or
RAG strategies worked and what failed. When handling new queries, the
agent will retrieve relevant memories to adjust its actions, including
which tools to use for a specific problem.

The advantages of Agentic RAG are quite clear, as it helps solve complex
problems. However, agentic RAG is not the solution for all RAG
pipelines. You have to consider the cost and latency of all these extra
LLM calls, tools, and operations. There is also the risk of incorrect
decisions or unnecessary retrieval steps.

And if a straightforward RAG pipeline can already retrieve the relevant
information and produce reliable results, there's little reason to
introduce unnecessary complexity. A simpler system will often be faster,
cheaper, and easier to maintain.

Now, here's an important question. What if the information we are
looking to retrieve is not just in text documents? What if it includes
images, diagrams, audio, or even video? And what if the information we
need lies in the relationships between the entities?

In the next part, we'll explore two other important approaches in RAG:
multimodal RAG and GraphRAG.

## GraphRAG: Connecting the Dots

Up to here, our retrieval methods and architectures helped us retrieve
the most relevant information. But sometimes, relevance is not enough by
itself. We also need to understand how different pieces of information
are connected and how their relationships can help us answer a question.

Imagine our ERP analogy: we have Customers, Products, Suppliers, Orders,
and Purchases. How is the customer related to the supplier? In
traditional databases, we have primary and foreign keys to establish the
relationships between records.

So say a customer places an order, the order contains one or more
products, and the products are supplied by one or more suppliers. In a
traditional database, the tables would be connected through primary and
foreign keys, allowing us to retrieve related information using SQL Join
operations.

![Part 5 Image 3 Erp Sql Tables Keys](../assets/images/part-5/part-5-image-3-erp-sql-tables-keys.png)

**GraphRAG** provides a solution to this problem in RAG architectures.
In GraphRAG, knowledge graphs are used to represent information as
entities and the relationships between them. In knowledge graphs,
entities are nodes, and their relationships are edges.

![Part 5 Image 4 Erp Knowledge Graph](../assets/images/part-5/part-5-image-4-erp-knowledge-graph.png)

When we add knowledge graphs, the system can identify the relationships
between chunks and entities to connect the information. Knowledge graphs
can be stored in graph databases such as Neo4j, Memgraph, and Google
Cloud Spanner Graph. In GraphRAG, this graph-based retrieval can also be
combined with traditional vector search.

When is GraphRAG useful? In addition to solving the relationship
problem, GraphRAG can also answer multi-hop questions, connect
fragmented information, and understand the larger pattern. It's
especially useful when relationships are complex, numerous, or spread
across different sources.

One note to consider in GraphRAG is that the graph is generally built
during the ingestion and indexing stage, and not from scratch every time
a query is sent to the system. Because extracting entities and
maintaining a knowledge graph adds upfront complexity and cost, GraphRAG
is best reserved for use cases where understanding the connections
between data points is truly essential.

## Multimodal RAG: Going Beyond Text

With GraphRAG, we expanded our retrieval system by connecting entities
and relationships. Up to here, our information included mostly text,
documents, and structured data.

What if we need to store our product images? Or scanned invoices and
purchase orders? Or audio recordings of customer service calls? Or
videos of our manufacturing processes?

This is where we will need a new approach: **Multimodal RAG**.

Multimodal RAG allows us to work with different data modalities,
including text, images, audio, and video. Just like standard RAG,
multimodal RAG also has the indexing, retrieval, and generation phases.
The difference is in how non-text data is handled.

![Part 5 Image 5 Multimodal Rag Unified Space Overview](../assets/images/part-5/part-5-image-5-multimodal-rag-unified-space-overview.png)

We have three approaches to make our multimodal data searchable. Of
course, we have to convert it into embeddings and store it in a vector
database.

- **Approach A (multimodal embeddings in a shared vector space):** A
  great example of this is EmbeddingGemma 2, where text, code, images,
  video, and audio are all encoded into a unified 768-dimensional vector
  space. Other popular encoders for this approach include CLIP and
  SigLIP (vision-language model families) that understand both text and
  images.

- **Approach B (Convert everything to text embeddings):** In this
  method, everything is converted into text before being embedded. For
  example, images are parsed through OCR or a vision-language model
  (VLM), audio is transcribed, and video is transcribed and summarized
  frame by frame so it can be converted into searchable text
  representations.

- **Approach C (Multi-Vector / ColPali-style):** Multi-vector (or
  ColPali-style) retrieval is a visual document search technique,
  popularized by the ColPali model, that represents a single page using
  many vectors instead of just one. In this method, entire PDF pages are
  treated as images rather than going through fragile OCR and layout
  parsing. Each page is split into visual patches and embedded directly,
  allowing the system to match specific parts of a page to a query
  during retrieval.

![Part 5 Image 6 Multimodal Rag Three Approaches](../assets/images/part-5/part-5-image-6-multimodal-rag-three-approaches.png)

In the generation part of our RAG pipeline, the query and the retrieved
content are passed to a multimodal LLM that can "see" the images and
read the text simultaneously to form a complete, accurate answer.

### Pros and Cons of Multimodal RAG

The main advantage of Multimodal RAG is that real-world data is rarely
just text and documents, so handling multiple data types makes your
system much more useful. Especially with visual-first approaches like
ColPali, the PDF parsing problem is largely solved: tables are not
broken, and layouts are not misread or lost. Accuracy also improves
because the original visual context is preserved rather than being lost
during text extraction.

The cons are the storage and memory needed (and hence cost). For
example, in multi-vector approaches, storing around 1,000 vectors per
page instead of one vector per page takes a massive amount of RAM and
disk space. There is also higher latency, since processing images,
audio, and video takes longer than processing plain text.

## Wrapping Up: Beyond One-Size-Fits-All RAG 

To wrap up our RAG quintet, I wanted to say there is no single approach
that works best for every problem. That's why we should understand the
trade-offs of each approach and choose the one that fits our specific
use case.

There are many other approaches to RAG, each designed to address
different problems. For example, corrective RAG evaluates the retrieved
information and takes corrective action when the results are irrelevant
or insufficient, such as refining the search or falling back to a web
search. Or we have self-RAG, which adds a self-evaluation step to the
pipeline. The LLM will assess whether retrieval is necessary, whether
the retrieved information is relevant, and whether the generated answer
is grounded or not. In vectorless RAG, retrieval methods are used
without storing your information in a vector database.

So in the end, when we learn all the underlying techniques, it's up to
us to decide how to design our architecture for the best results for our
problem. An effective RAG system is not just about finding relevant
chunks; it's about understanding the problem we need to solve, and
choosing the correct combination of retrieval methods, components, and
architecture.

The goal isn't to build the most complex RAG system, but to build the
one that provides the most accurate, reliable, and efficient results for
the task at hand.

> 📖 **Read the original article on Substack:** [The RAG Deep Dive — Part 5: Designing the Right RAG Architecture](https://sgflyinghigherai.substack.com/p/the-rag-deep-dive-designing-the-right)
---

| ← [Previous: Part 4](part-4-naive-to-advanced-rag.md) | [Table of Contents](../README.md) | [Back to Table of Contents →](../README.md) |

*Flying Higher AI · Sahar*
