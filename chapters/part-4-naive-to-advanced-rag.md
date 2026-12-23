# The RAG Deep Dive: From Naive to Advanced RAG — Part 4

> Understanding where basic RAG pipelines break down, and how pre-retrieval, retrieval, and post-retrieval techniques make them production-ready.

| ← [Previous: Part 3](part-3-ingestion-and-retrieval.md) | [Table of Contents](../README.md) | [Next: Part 5 →](part-5-rag-architectures.md) |

---
![Part 4: From Naive to Advanced RAG](../assets/images/part-4/part-4-mainimage.png)
## Beyond the Search Engine: Why RAG Architecture Matters 

In Parts 1-3, I expanded on the evolution of information retrieval, key
terminology, and the core elements of the RAG pipeline. These included
lexical and semantic search, embeddings, ingestion, chunking, vector
databases, hybrid search, and cross-encoder reranking.

But what happens if the query we send into the pipeline is the problem?

Or what if the answer doesn't live in a single chunk?

When we retrieve the right chunks, how do we make sure the LLM actually
sees what matters without getting overwhelmed?

Or what if the answer is there, but the result comes back empty or
wrong?

And many other what-ifs...

It turns out real-world problems will not be solved with a great search
engine alone. In this article, I’ll discuss how RAG architectures have
evolved beyond basic retrieval, and how different approaches can make
these systems more dynamic, adaptive, and capable of handling complex
questions.

## Naive RAG: The Baseline Pipeline and Where It Breaks 

One of the simplest implementations of RAG is called Naive RAG (or Basic
RAG). The two main capabilities of Naive RAG are, first, information
retrieval from an external knowledge source, and second, text
generation, where an LLM uses that retrieved context to generate an
informed answer.

The reason it's called Naive RAG is that it is a straightforward
architecture, using a simple retrieval-and-generation process with no
additional optimization or decision-making. In Naive RAG, we assume that
the best scenario happens: the original query is of good quality, the
retrieved chunks are relevant, and the LLM can generate a correct
answer. But when we assume nothing goes wrong, we'll get poor results
once things do.

### What are the limitations of Naive RAG?

**1. Ambiguity in the user's query:** One issue might be vague,
incomplete, or poorly phrased questions from the user.

- *(Example: A user asks, "How does it work?" without specifying what
  "it" is or "What are the main differences?” where we don’t know which
  differences the user is asking about)*

**2. Limited retrieval quality:** Naive RAG usually relies on basic
vector similarity search, which can miss exact keywords or rank less
relevant chunks too high. This can be solved with hybrid retrieval,
reranking, and other strategies.

- *(Example: Searching for a specific error code like "ERR-409" or a
  specific author's last name where semantic search struggles to match
  the exact term; or retrieving a chunk that talks generally about a
  topic instead of the exact paragraph with the answer.)*

**3. Fragmented information:** Maybe the answer we're looking for is
distributed among several books, documents, or chunks. In a Naive RAG
pipeline, we might only retrieve one or two relevant passages and fail
to connect the bigger picture.

**4. Context limitations:** In this case, say we find the correct
information, but it doesn't fit into the LLM's context window, or even
if it does, it gets buried within other information. If we retrieve too
much context, we might find ourselves with irrelevant information,
repeated passages, contradictory information, or increased token
consumption and latency.

**5. No verification of retrieval:** How can our Naive RAG pipeline
evaluate whether our results are correct or relevant? What if the
retrieved information is incomplete or not useful? In a naive setup, the
LLM blindly trusts whatever it receives.

![Part 4 Image 1 Naive Rag Limitations](../assets/images/part-4/part-4-image-1-naive-rag-limitations.png)

Naive RAG is a great starting point for quick prototypes, simple Q&A
bots, or small, clean datasets. However, once you move into messy,
real-world use cases, these limitations quickly add up. To fix them, we
need to stop treating RAG as a single straight line and start optimizing
every stage of the pipeline. That is where Advanced RAG comes in.

![Part 4 Image 2 Naive Rag Pipeline](../assets/images/part-4/part-4-image-2-naive-rag-pipeline.png)

## Advanced RAG: Optimizing Every Stage of the Pipeline

So we discussed that Naive RAG "assumes" everything is correct and
peachy. But real-world data is messy and far from peachy. Therefore, we
need to use different techniques to optimize our RAG pipeline.

This is where Advanced RAG comes in. Advanced RAG is not a single
specific architecture; rather, it is an umbrella term for the techniques
used to improve our RAG results in terms of quality, relevance, and
reliability.

In an Advanced RAG pipeline, we might improve the query before the
search, or use multiple retrieval stages. We can also refine and
evaluate the retrieved information before generating an answer, or
improve how our context is presented to the LLM. These techniques are
summarized into three stages: **pre-retrieval** (preparing the query and
data), **retrieval** (finding the right information), and
**post-retrieval** (refining the results).

![Part 4 Image 3 Advanced Rag Pipeline](../assets/images/part-4/part-4-image-3-advanced-rag-pipeline.png)

### **Stage 1: Pre-Retrieval (Fixing the Query)** 

Pre-Retrieval actually has two sides: **index optimization** (how we
chunk, structure, and tag our documents with metadata before anyone even
asks a question) and **query optimization** (fixing the user's input
before it hits the search engine).

Since we already covered chunking and metadata in earlier parts, we will
focus here on the query side. This part is important because it is the
starting point of our RAG pipeline and handles the initial input. And if
our initial input is faulty, we will get a faulty output.

#### Query Rewriting

Here are a few examples of how a vague query can be rewritten using user
context or metadata before it ever hits the search engine:

**1. Vacation & PTO**

- **Faulty:** "How many vacation days do I get?"

- **Corrected:** "How many annual PTO days do full-time employees in
  Germany receive under the 2026 EU Employee Handbook?"

**2. Software Access**

- **Faulty:** "How do I get access to the CRM?"

- **Corrected:** "What is the IT approval workflow for provisioning a
  Salesforce Sales Cloud seat for a new Account Executive?"

**3. Refund Policy**

- **Faulty:** "Can the customer get a refund?"

- **Corrected:** "What is the refund eligibility window for annual SaaS
  subscriptions canceled within 14 days of renewal?"

So basically, we need to be specific in our query to get relevant
results. Sometimes there might also be a vocabulary mismatch. For
example, the user asks *"How many sick days do I have?"* while the
employee handbook only calls it *"Medical Leave of Absence (MLOA)."*
This goes for synonyms and internal jargon as well. Or maybe the query
is completely irrelevant to our corpus. The pre-retrieval stage should
catch this and handle it before it wastes resources going through the
rest of the pipeline.

![Part 4 Image 8 Retrieval Methods](../assets/images/part-4/part-4-image-8-retrieval-methods.png)

#### Complex Questions (Query Decomposition)

Other problems that can break our pipeline before we even search are
complex, multi-part questions. Here are two examples of complex
questions and how they can be broken down into simpler sub-queries
before we feed them into our retrieval system:

**1. Multi-Hop Policy + Approval + Exception Query**

- **Complex question:** "If a senior engineer books a last-minute flight
  to Munich for a client meeting and pays with a personal card, what is
  the reimbursement cap, who has to sign off, and what happens if they
  submit the receipt two months later?"

- **Why it's hard for RAG:** It mixes travel rules, flight exceptions,
  approval tiers, payment proof requirements, and late-submission
  penalties across multiple policy sections.

- **Broken down / simplified queries:**

  - "What is the corporate travel policy on booking flights versus rail
    and required approvals?"

  - "What are the expense approval thresholds and required receipt
    documentation for reimbursement?"

  - "What is the deadline and penalty for late expense claim
    submissions?"

**2. Cross-Document Comparison + Cost/Risk Trade-Off Query**

- **Complex question:** "How do our vendor termination notice periods,
  early exit fees, and post-exit data or equipment rules compare across
  our software and facility contracts if we scale down next year?"

- **Why it's hard for RAG:** It requires pulling distinct clauses from
  unrelated contracts and comparing asymmetric concepts (notice windows,
  financial penalties, data export/purge rules, and hardware
  obligations).

- **Broken down / simplified queries:**

  - "What are the termination notice periods and early termination fees
    in our active vendor contracts?"

  - "What happens to company data, export access, and equipment upon
    contract termination or expiration?"

![Part 4 Image 4 Query Rewriting](../assets/images/part-4/part-4-image-4-query-rewriting.png)

#### HyDE (Hypothetical Document Embeddings)

The HyDE technique is an interesting method that creates a fake
"hypothetical answer" to the query first, embeds that answer, and uses
it to search the real documents. Why? Because questions and answers
often look very different in vector space. A short, casual question
rarely shares the same phrasing as a formal policy paragraph. By
generating a fake answer first, we turn a *question-to-document* search
into a *document-to-document* search, which lands much closer to the
real chunks in our database.

It works like this: the LLM takes the query and writes a short,
answer-style "fake" passage, embeds it, and uses it to search against
our stored document chunks to pull the closest real matches. Once the
real matches are found, the fake passage is thrown away and never shown
to the user, while the real retrieved chunks are passed to the LLM to
generate the final answer.

This helps a lot when user queries are short, vague, or phrased very
differently from the technical language in your documents. However, the
trade-offs are that it adds extra cost and latency, and it can actually
mislead the search if the LLM hallucinates the wrong terms or does not
know your company's internal jargon.

![Part 4 Image 6 Hyde](../assets/images/part-4/part-4-image-6-hyde.png)

Query Routing

This technique is one of my favorites, mainly because it makes the most
sense. Before we send our query into the RAG pipeline, we first
categorize and classify it.

This is a decision-making step that inspects the user query and sends it
to the most relevant data source, tool, or execution path. It can be
done through LLM-based routing or System One decision models (like
TypeSafe's Jev or Google's Gemini Decision 1, which output fast,
structured routing decisions instead of generating text).

Another option is using **Semantic Routers**(a fast routing layer that
embeds the user's query and matches it against predefined example routes
using vector similarity, without needing to call an LLM) , which embed
the user's query and match it against a small set of predefined example
routes using vector similarity, making the routing decision much faster
and cheaper than calling an LLM. Finally, one of the most reliable
methods is using explicit logic, filters, keywords, and file-type checks
to route deterministically. This is where the metadata filtering we
discussed in <span class="mark">Part 3</span> comes in as well.

All of these make up our Pre-Retrieval stage, focusing on how to improve
and direct the user's query so we get the best possible results.

![Part 4 Image 7 Query Routing](../assets/images/part-4/part-4-image-7-query-routing.png)

### **Stage 2: Retrieval (Smarter Ways to Find the Right Context)**

After our query optimization, we reach the retrieval stage. We already
discussed some key methods for optimizing retrieval in Part 3, including
Hybrid Search (using RRF and Weighted Score Fusion) and Metadata
Filtering.

Beyond those, there are other strategies we can use during retrieval to
handle harder searches, including multi-query retrieval, iterative
retrieval, and multi-hop retrieval.

Multi-query retrieval

Multi-query retrieval generates several alternative phrasings of our
query to cast a wider net and approach the same topic from different
angles. These queries are run against our knowledge base and the results
are combined, with the duplicates removed. This method helps the system
find information that might be missed in a single search due to the way
our query is formed.

For example, if the user asks *"What are the costs for a bespoke ERP
system?"*, our system might also search for:

- *"What factors influence the cost of developing a custom ERP
  solution?"*

- *"What is the estimated budget for building a tailor-made ERP system,
  including development, implementation, and maintenance?"*

Iterative retrieval

With iterative retrieval, the system examines the initial results,
identifies what is missing, and performs another search to fill in the
gaps. This process might repeat several times, hence the term
"iterative."

Using the same example, *"What are the costs for a bespoke ERP
system?"*, the first search might return general development cost
estimates. The system then identifies missing details such as
customization, maintenance, and staffing, and runs additional searches
to find that information for the best results.

Multi-hop retrieval

Sometimes our query requires connecting information across multiple
sources. With multi-hop retrieval, the system performs a sequence of
searches, using a specific fact discovered in one step to form the query
for the next.

In our example query, *"What would it cost to build a bespoke ERP system
for a manufacturing company?"*, the system first searches for the core
modules a manufacturing company requires and identifies inventory
management and supply chain management. It then uses those findings to
run a second search for the development costs of those specific modules,
combining the results to estimate the overall cost.

![Part 4 Image 9 Post Retrieval](../assets/images/part-4/part-4-image-9-post-retrieval.png)

### **Stage 3: Post-Retrieval (Cleaning Up Before the LLM Reads)**

Once we have retrieved our information, there is one more step. Even
after finding our relevant chunks, we may have duplicates,
irrelevancies, or simply too much information for the LLM to process and
produce the best output. Here, we can use post-retrieval techniques to
refine the results before passing them on to the LLM:

- **Reranking:** Reorders retrieved chunks based on how relevant they
  are to the user's query. A reranker gives higher priority to the most
  useful results. (We covered cross-encoder reranking in Part 3.)

- **Deduplication:** Removes duplicate or highly similar chunks so the
  LLM does not receive the same information multiple times.

- **Context compression:** Reduces the amount of retrieved text by
  removing unnecessary details while preserving the information needed
  to answer the question.

- **Context selection and ordering:** Selects the most useful chunks and
  arranges them in a logical order, helping the LLM understand how the
  information fits together.

- **Grounding and relevance checks:** Checks whether the retrieved
  context actually supports answering the user's question and contains
  enough relevant information. If the results are insufficient or
  unreliable, the system may trigger another retrieval step or avoid
  generating an unsupported answer.

![Part 4 Image 5 Query Decomposition](../assets/images/part-4/part-4-image-5-query-decomposition.png)

### **From Better Retrieval to Different RAG Architectures**

Up to here, we learned that Advanced RAG improves our architecture and
pipeline, from refining the user query to checking information before it
is passed on to the LLM.

There are still other nuances to consider. What if we need multiple
retrieval paths, connections between documents, or more sophisticated
engineering?

In the next part, I will explore other RAG architectures, including
Modular RAG, GraphRAG, and Agentic RAG.

> 📖 **Read the original article on Substack:** [The RAG Deep Dive — Part 4: From Naive to Advanced RAG](https://sgflyinghigherai.substack.com/p/the-rag-deep-dive-from-naive-to-advanced) 

---

| ← [Previous: Part 3](part-3-ingestion-and-retrieval.md) | [Table of Contents](../README.md) | [Next: Part 5 →](part-5-rag-architectures.md) |

*Flying Higher AI · Sahar*
