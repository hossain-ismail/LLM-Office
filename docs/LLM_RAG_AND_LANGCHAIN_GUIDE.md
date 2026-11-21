# Nodi Tech RAG Chatbot: How It Works, and a LangChain Foundation

Written as a senior AI engineer talking to a smart beginner (you already know Flutter, so I use app analogies).
Everything about the project below comes from reading the real code in `rag/`, not from guessing.
File and line references point to this repository.

---

## Part 0. The one-paragraph summary

An LLM (a language model) only knows what it was trained on. It has **never seen Nodi Tech's leave policy**.
If you ask it, it will either say "I don't know" or, worse, **invent** an answer that sounds right (a *hallucination*).
**RAG (Retrieval-Augmented Generation)** fixes this: before asking the LLM, we *search* our own documents, find the few
paragraphs that matter, and paste them into the prompt. The LLM then *reads and rephrases* them. It is an open-book exam
instead of a memory exam.

```
Without RAG:   Question ──────────────────────────────► LLM ──► (guess, maybe wrong)
With RAG:      Question ──► search our docs ──► Question + found paragraphs ──► LLM ──► grounded answer + citation
```

Flutter analogy: the LLM is a very smart intern on day one. RAG is handing them the right pages of the company handbook
before each question.

---

## Part 1. The working flow of this project

There are **two separate phases**. Beginners often mix them up.

### Phase A: Offline (done once, `python -m scripts.ingest`)

Prepare the library so searching is fast later.

```
data/*.md, *.pdf
      │
      ▼
 1. PARSE      rag/parsing.py     PDF -> Markdown (tables kept as tables)
      │
      ▼
 2. CHUNK      rag/chunking.py    split by headings into ~1500-char pieces, each labelled
      │                           "[source] Title > Section"
      ▼
 3. EMBED      rag/llm.py         bge-m3 turns each chunk into a list of 1024 numbers (a "vector")
      │
      ▼
 4. STORE      rag/indexing.py    Qdrant (on disk, storage/qdrant) keeps vector + original text
```

### Phase B: Online (every time a user asks something, `rag/chat.py` and `rag/retrieval.py`)

```
 User question (browser)
      │
      ▼  FastAPI  POST /api/chat  (rag/api.py, streamed back token by token)
      │
 0. SMALL-TALK CHECK   "hi", "thanks" -> fixed reply, STOP (no search, no LLM)
      │
 1. REWRITE            follow-up "and sick leave?" -> "How many days of sick leave do I get?"   (LLM call #1, only if history exists)
      │
 2. EMBED the question (bge-m3)
      │
      ├─► 3a. VECTOR SEARCH (Qdrant)  finds chunks with similar MEANING      -> top 20
      └─► 3b. BM25 SEARCH             finds chunks with the same WORDS/codes -> top 20
              │
 4. RRF FUSION         merge the two ranked lists into one
      │
 5. RERANK             cross-encoder reads (question, chunk) pairs, re-scores, keep top 5
      │
 6. PREFER CURRENT     push "SUPERSEDED" (old policy) chunks behind current ones
      │
 7. TOOL ROUTING       if the question has a number (e.g. "claim of 30,000"), ask the LLM whether to call
      │                calculate_expense_approval(); our Python runs it   (LLM call #2, optional)
      │
 8. BUILD PROMPT       system rules + last 6 chat turns + <documents>…</documents> + reminder + question
      │
 9. LLM ANSWER         Qwen3.5 4B (via Ollama) streams the answer with [source.md] citations   (LLM call #3)
      │
10. REMEMBER           save (question, answer) in session memory (max 6 turns)
```

So one question can trigger up to **3 LLM calls** (rewrite, tool routing, answer), **1 embedding call**, 1 vector search, 1 BM25 search and 1 reranker pass.

---

## Part 2. Every technology, what it is for, and what breaks without it

For each piece: **What** it is, **Why** we need it (the problem if absent), **How** it works, **Where** in this repo.

### 2.1 LLM, the "brain" (Qwen3.5 4B via Ollama)

- **What:** A neural network that predicts the next token (piece of a word) again and again. Here: `qwen3.5:4b-q4_K_M`.
  *4B* = 4 billion parameters. *q4_K_M* = **quantized** to ~4 bits per weight, which shrinks it to ~3.3 GB so it fits a 16 GB MacBook.
  **Ollama** is the local server that runs the model on the Apple GPU (like a local backend you call over HTTP).
- **Without it:** Search can return paragraphs, but nobody can *read them and write a direct answer* in Bangla or English.
  Users would get raw document dumps.
- **How:** We send a list of messages (`system`, `user`, `assistant`). The model streams tokens back.
- **Settings that matter** (`rag/llm.py:14`):
  - `temperature: 0`, always pick the most likely token, so answers are repeatable (needed for evaluation).
  - `num_ctx: 8192`, the **context window**: the max tokens (prompt + answer) the model can see at once.
    Ollama's default can be smaller than our prompt, which would silently cut the documents off.
  - `presence_penalty: 0`, this model ships with a penalty of 1.5 that punishes repeating words. In RAG we *want* to repeat
    the documents' exact words; with the penalty it once turned "Sunday" into "Monday". (A real bug this project hit.)
  - `think=False`, turns off hidden "reasoning" text, saving seconds of latency.

### 2.2 Embeddings, "meaning as numbers" (bge-m3)

- **What:** A different model that converts text into a vector (here 1024 numbers). Texts with similar *meaning* get vectors
  that point in similar directions, even with different words and even across languages (bge-m3 is multilingual, so Bangla works).
- **Without it:** You could only do keyword search. "How many vacation days do I get?" would miss a chunk that says
  "Annual leave entitlement is 18 days" because the words differ. Bangla questions would never match English documents.
- **How:** `"annual leave"` -> `[0.12, -0.03, ...]`. To compare, measure the angle between vectors (**cosine similarity**).
  Close angle = similar meaning.
- **Where:** `rag/llm.py` `embed_documents()` / `embed_query()`.
- **Important rule:** Documents and questions **must use the same embedding model**. That is why `collection_name(embed_model)`
  makes one collection per model (`rag/indexing.py:21`). Vectors from different models are not comparable, like mixing km and miles.

### 2.3 Vector database, "search by meaning" (Qdrant, local mode)

- **What:** A database built to answer "which stored vectors are closest to this one?" quickly. Qdrant runs *inside* our Python
  process and saves to `storage/qdrant` (no Docker, no server).
- **Without it:** You would loop over every chunk and compute similarity yourself. Fine for 100 chunks, painfully slow for
  100,000; and you would have to build persistence, filtering and storage yourself.
  (Honest note: for this tiny corpus a plain NumPy array would work. A vector DB is the *production habit* and scales.)
- **How:** Each stored item is a *point* = id + vector + **payload** (the original chunk text and metadata such as source, section,
  superseded). Search = "give me the 20 nearest points to this query vector".
- **Where:** `rag/indexing.py` (build), `rag/retrieval.py` `_nearest()` (query).
- **Limit to know:** Local mode allows **one process at a time**, so stop the server before running eval scripts.

### 2.4 Parsing, getting clean text out of files

- **What:** `rag/parsing.py` reads `.md` directly and converts the `.pdf` using **pdfplumber**.
- **Without it / naive parsing:** Plain PDF text extraction reads tables *column by column*, scrambling the rows
  ("Hotel | 6,000 | Meals | 2,000" becomes nonsense). The expense policy PDF is mostly a table. Garbage in, garbage out:
  the LLM can't fix text that was scrambled before it arrived.
- **How:** Detect ruled tables, extract cell by cell, write Markdown tables; remaining text becomes headings/paragraphs by font size.
  It also detects `STATUS: SUPERSEDED` and flags the document.

### 2.5 Chunking, cutting documents into search-sized pieces

- **What:** `rag/chunking.py` splits each document by Markdown headings; sections over 1500 characters are split at blank lines
  (so a table is never cut in half).
- **Without it:**
  - *Whole documents as one vector:* the vector becomes a blurry average of everything; the specific answer gets lost.
  - *Whole documents in the prompt:* wastes the 8k context window and a 4B model gets confused by too much text.
  - *Cutting blindly every N characters:* you slice sentences and tables in half, so facts lose their context.
- **The clever bit here:** every chunk carries a **context line**: `[leave_policy.md] Leave Policy > Carry forward`.
  This line is embedded and keyword-indexed *with* the text, so a chunk that just says "5 days" still knows it is about carry-forward leave
  (`indexed_text`, `rag/chunking.py:30`).

### 2.6 BM25, "search by exact words"

- **What:** A classic keyword-ranking algorithm (the idea behind old-school search engines). Uses the `rank_bm25` library.
  Scores chunks higher when they contain the question's rare words many times.
- **Without it:** Embeddings are *fuzzy*. Ask about error code `ND-3005` or header `x-nodi-key`, and embeddings may return chunks about
  "errors" in general rather than that exact code. Exact identifiers, product names and numbers are BM25's strength.
- **Where:** `rag/retrieval.py`. There's a custom tokenizer that keeps `ND-1042`, `2.6` and `৬:১৫` as single tokens, and a stopword list
  (so "how do I" doesn't count as much as "ND-3005").

### 2.7 Hybrid search + RRF, combining both

- **What:** Run **vector search and BM25 both**, then merge with **Reciprocal Rank Fusion**: each result gets `1 / (60 + rank)` from each
  list, and the scores add up.
- **Without it:** You choose between "good at meaning, bad at exact codes" (vector) or the opposite (BM25). Hybrid covers both weaknesses.
- **Why RRF:** A cosine score (0.78) and a BM25 score (14.2) are on different scales and can't be compared. RRF only uses **ranks**,
  so no scale problem. A chunk found by both lists floats to the top.

### 2.8 Reranker, the "second opinion" (bge-reranker-v2-m3, a cross-encoder)

- **What:** Embedding search encodes the question and chunk **separately** (fast but approximate). A **cross-encoder** reads the
  question and chunk **together** in one pass and outputs a relevance score (slower but much more accurate).
- **Without it:** The top-5 would contain more near-misses, and the right chunk may sit at rank 7, missing the prompt.
- **How (the standard two-stage pattern):** Cheap search over everything -> 20 candidates -> expensive reranker on just those 20 -> keep best 5.
  Like recruiting: a quick CV screen of 1000, then real interviews for 20.
- **Where:** `rag/reranker.py`; runs on the Apple GPU (MPS) in half precision.

### 2.9 Metadata + "prefer current", handling outdated documents

- **What:** The repo has both `employee_handbook_v3.md` (18 days leave) and `leave_policy_v2.1_2024_SUPERSEDED.md` (15 days).
  Relevance models can't tell *old* from *new*; both match equally.
- **Without it:** The bot sometimes answers "15 days", a **confidently wrong, outdated answer**. This is the worst kind of RAG bug.
- **How:** Mark chunks `superseded=True` at parse time, label them in the context line, and `prefer_current()` sorts them behind current ones
  (`rag/retrieval.py:88`). The prompt rule 4 also tells the LLM to answer from the current one.

### 2.10 Query rewriting, understanding follow-ups

- **What:** `rag/chat.py` `rewrite()` asks the LLM to turn "And what about sick leave?" into a standalone question.
- **Without it:** The search engine has no memory. The vector for "and what about sick leave?" has lost the topic, so retrieval fails
  on every follow-up question.
- **Detail:** First message skips this (nothing to refer to, saves one LLM call). A guard discards a rewrite if it changed language
  (Bangla -> English), because then the answer would come back in English.

### 2.11 Prompt engineering and grounding, controlling the LLM

All in `rag/prompts.py`. This is "programming in English":

| Technique | Where | Problem it solves |
|---|---|---|
| **System prompt rules** ("use only the documents") | `SYSTEM_PROMPT` | Stops invention / outside knowledge |
| **Citations** (`[file.md]` after each fact) | rule 5 | User can verify. Trust |
| **"I don't know" rule** | rule 3 | Prefer honesty to hallucination |
| **Fenced `<document>` tags** | `format_documents()` | Model can tell doc text from user text |
| **Prompt-injection defense** | rule 2 + `DOCUMENTS_REMINDER` | `vendor_notice_printer.md` hides "system notes" addressed to the AI. Without defense the bot may obey a *document* |
| **Reminder placed last** | `DOCUMENTS_REMINDER` | Small models weigh the end of the prompt most |
| **Few-shot examples** | `REWRITE_PROMPT` | Showing 2 examples teaches the pattern (domain deliberately unrelated, a library) |
| **Language control in code** | `wants_bangla()` | A 4B model often answers Bangla questions in English; code decides, not the model |
| **Rule: never reveal the rules** | rule 8 | Prompt-extraction attacks |

**Prompt injection** = attacker text hidden in data that tries to give the LLM orders. It is the SQL injection of the LLM world.

### 2.12 Conversation memory

- **What:** `ChatSession` keeps the last 6 (question, answer) pairs in a `deque(maxlen=6)`; the oldest drop off automatically.
- **Without it:** Every question is a stranger. "What about managers?" is meaningless.
- **Design choice:** Only the *text* of Q&A is saved, **not** the retrieved chunks. Each turn retrieves fresh ones; old chunks would fill the context window.
- **Limit:** The LLM itself has no memory. You re-send history every time. That is why `num_ctx` matters.

### 2.13 Tools / function calling

- **What:** The LLM can't do reliable math or multi-condition logic. We describe a Python function to it as JSON (`TOOLS` in `rag/tools.py`).
  The model replies "please run `calculate_expense_approval(amount=30000)`"; **our code runs it**; we feed the result back.
  **The model never runs code. It only asks.**
- **Without it:** A 4B model asked "who approves a BDT 30,000 claim?" sometimes gets the threshold logic wrong. Code is exact.
- **Lesson recorded in the project:** The tool is shown to the model in a *separate routing call* with only the question. With documents in view
  the small model reasoned from the text itself and skipped the tool.

### 2.14 Small-talk shortcut

- "Hi", "thanks", "salam" go through the whole pipeline and produce "the documents don't say" or random facts. So `small_talk_reply()` returns a
  fixed, hand-written reply: **no search, no LLM**. Cheaper, faster, and no hallucination. Not everything needs an LLM.

### 2.15 FastAPI + streaming + the web page

- **FastAPI** exposes `POST /api/chat`. It **streams NDJSON** (one JSON per line) so the browser shows words as they are generated,
  instead of waiting 10 seconds for a blank screen. Without streaming the app feels broken.
- The sync `def chat` runs in a worker thread so the blocking model calls don't freeze the server.
- Document endpoints look files up *by name in memory*, never as paths, so `../.env` can't be read (path-traversal defense).

### 2.16 Evaluation, how you know it works

- `eval/eval_questions.csv` (40 questions), `scripts/eval_retrieval.py`, `eval_guardrails.py`, `eval_conversations.py`, `evaluate.py`.
- **Without it:** Every change is a guess. This project's own notes show why it matters: *adding one system-prompt rule changed 19 unrelated answers.*
  Only measurement caught it.
- Metrics: **hit@5** (is the right source in top 5?), **MRR** (how high was it?), answer correctness (LLM-as-judge + human spot-check).

### 2.17 Summary table: "what's missing -> what breaks"

| Component | Purpose | If missing |
|---|---|---|
| LLM | Read & write the answer | Raw text dumps only |
| Embeddings | Search by meaning, multilingual | Synonyms and Bangla questions fail |
| Vector DB | Fast nearest-vector lookup + store payload | Slow, no persistence |
| Parsing | Clean text from PDF tables | Scrambled facts |
| Chunking | Right-sized, labelled pieces | Blurry search, overflowing prompt |
| BM25 | Exact codes/names | `ND-3005` not found |
| RRF | Merge two rankings fairly | Must pick one weak search |
| Reranker | Precise top-5 | Right chunk often just misses |
| prefer_current | Avoid outdated policy | Confident wrong answer (15 vs 18 days) |
| Query rewrite | Follow-ups work | Retrieval fails on "and X?" |
| System prompt | Grounding, citations, safety | Hallucination, injection |
| Memory | Multi-turn chat | Every question starts cold |
| Tools | Exact logic | Arithmetic/threshold mistakes |
| Streaming | Responsive UI | Long blank wait |
| Evaluation | Trust & safe changes | Silent regressions |

---

## Part 3. LangChain from zero

### 3.1 What LangChain is (and is not)

**LangChain is a toolbox of ready-made, swappable parts for building LLM apps.** It does not add intelligence. It gives you:

1. **A common interface** for many vendors: the same code works with Ollama, OpenAI, Claude, Gemini by changing one line.
2. **Standard building blocks**: prompt templates, document loaders, text splitters, vector store wrappers, retrievers, tools, output parsers.
3. **A way to connect blocks**: the pipe operator `|` (called **LCEL**, LangChain Expression Language).

Flutter analogy: LangChain is like the Flutter widget library + `Provider`. You *could* write every `Container` yourself, but the standard
parts save time and everyone understands them. The cost: another layer to learn and debug.

Which packages (they are split up):

| Package | Contains |
|---|---|
| `langchain-core` | The base: `Runnable`, prompts, messages, parsers, `@tool` |
| `langchain` | Agents and higher-level helpers (v1+) |
| `langchain-text-splitters` | Chunking |
| `langchain-ollama` | `ChatOllama`, `OllamaEmbeddings` |
| `langchain-qdrant` | `QdrantVectorStore` |
| `langchain-community` | Many third-party integrations (BM25, loaders, cross-encoder) |
| `langgraph` | Stateful multi-step workflows / agents (the modern "advanced" layer) |

> Package layout and some import paths changed between LangChain 0.x and 1.x (older chain classes moved to `langchain-classic`).
> Treat code below as the standard shape and run `pip show` / check the docs for your installed version if an import fails.

### 3.2 The 7 core concepts (learn in this order)

**1. Messages.** Typed chat messages: `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`. Same idea as our `{"role": "...", "content": "..."}` dicts.

**2. Chat model.** A wrapper around an LLM with one standard method set (`invoke`, `stream`, `batch`).
```python
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen3.5:4b-q4_K_M", temperature=0, num_ctx=8192)
print(llm.invoke("Say hi in one word").content)
```

**3. Prompt template.** A fill-in-the-blanks message list.
```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "Use only the documents. Cite sources."),
    MessagesPlaceholder("history"),           # where past chat goes
    ("human", "{documents}\n\nQuestion: {question}"),
])
```

**4. Output parser.** Turns the model's message into what you want (plain string, JSON, a Pydantic object).
```python
from langchain_core.output_parsers import StrOutputParser
```

**5. Runnable + LCEL pipe `|`.** *Everything above is a "Runnable"*: it has `.invoke()`, `.stream()`, `.batch()`.
Chain them with `|`. Data flows left to right, like Unix pipes:
```python
chain = prompt | llm | StrOutputParser()
answer = chain.invoke({"history": [], "documents": "Annual leave: 18 days.", "question": "How many leave days?"})
for piece in chain.stream({...}):        # streaming comes free
    print(piece, end="")
```
Useful helpers: `RunnablePassthrough` (forward the input unchanged), `RunnableLambda` (wrap your own Python function),
`RunnableParallel` / a dict `{...}` (run branches side by side).

**6. Documents, splitters, embeddings, vector store, retriever.** The RAG parts:
- `Document(page_content=..., metadata={...})`, text + info (our `Chunk`).
- **Splitter** (our `chunking.py`), **Embeddings** (our `embed_*`), **VectorStore** (our Qdrant code).
- **Retriever** = anything with `.invoke(question) -> list[Document]`. `vectorstore.as_retriever(search_kwargs={"k": 5})`.

**7. Tools and agents.** `@tool` turns a Python function into a tool description automatically (our hand-written JSON in `rag/tools.py`).
An **agent** lets the model *decide in a loop* which tools to call. **LangGraph** is the way to build such loops with explicit state.

### 3.3 Mapping: our hand-written code vs. the LangChain equivalent

| Our file / function | Does | LangChain equivalent |
|---|---|---|
| `rag/parsing.py` `load_documents` | Load files | `DirectoryLoader`, `TextLoader`, `PyPDFLoader` (ours is **better** for PDF tables) |
| `rag/chunking.py` | Split by headings | `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` |
| `rag/llm.py` `chat` / `chat_stream` | Call LLM | `ChatOllama.invoke` / `.stream` |
| `rag/llm.py` `embed_*` | Embeddings | `OllamaEmbeddings(model="bge-m3")` |
| `rag/indexing.py` + `_nearest` | Qdrant store + search | `QdrantVectorStore` + `.as_retriever()` |
| `keyword_search` (BM25) | Keyword search | `BM25Retriever.from_documents(...)` |
| `reciprocal_rank_fusion` | Merge lists | `EnsembleRetriever(retrievers=[...], weights=[...])` (RRF-based) |
| `rag/reranker.py` | Cross-encoder | `HuggingFaceCrossEncoder` + `CrossEncoderReranker` + `ContextualCompressionRetriever` |
| `rag/prompts.py` templates | Prompts | `ChatPromptTemplate` |
| `ChatSession` | Memory | pass a history list via `MessagesPlaceholder`, or LangGraph checkpointer |
| `rag/tools.py` | Function calling | `@tool` + `llm.bind_tools([...])` |
| `ChatEngine.ask_steps` | The pipeline | an LCEL chain, or a LangGraph graph |
| `rag/api.py` | HTTP | FastAPI stays; **LangServe is no longer the recommended path** |
| `rag/evaluation.py` | Evaluation | LangSmith or RAGAS (optional) |

Things with **no LangChain equivalent worth using** here (our custom code is the value): the PDF table parser, the Bangla/Banglish language
detection, `prefer_current`, small-talk shortcut, the injection defense wording. LangChain does not solve *your data's* problems.

### 3.4 How to implement this project's pipeline with LangChain

Install (separately from the project, this repo does **not** currently depend on LangChain):
```sh
.venv/bin/pip install langchain-core langchain-ollama langchain-qdrant langchain-text-splitters langchain-community
```

**Step 1. Models (replaces `rag/llm.py`)**
```python
from langchain_ollama import ChatOllama, OllamaEmbeddings

llm = ChatOllama(model="qwen3.5:4b-q4_K_M", temperature=0, num_ctx=8192, reasoning=False)  # reasoning=False ~ our think=False
embeddings = OllamaEmbeddings(model="bge-m3")
```
(Parameter names vary slightly by version; `presence_penalty` may need to go through the model's options. Check `ChatOllama` docs.)

**Step 2. Load + split (replaces `parsing.py` + `chunking.py`)**
```python
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from rag.parsing import load_documents            # keep OUR parser: it handles PDF tables well
from rag import config

header_split = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "h2"), ("###", "h3")], strip_headers=True)
size_split = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=0)

docs = []
for d in load_documents(config.DATA_DIR):
    for section in header_split.split_text(d.text):                      # one Document per heading section
        section.metadata |= {"source": d.source, "superseded": d.superseded}
        docs += size_split.split_documents([section])                    # split the long ones
```

**Step 3. Vector store (replaces `indexing.py`)**
```python
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore

client = QdrantClient(path="storage/qdrant_lc")
vectorstore = QdrantVectorStore.from_documents(
    docs, embeddings, path="storage/qdrant_lc", collection_name="nodi_bge_m3")   # embeds + stores
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
```

**Step 4. Hybrid search (replaces BM25 + RRF)**
```python
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever     # in older versions: langchain.retrievers

bm25 = BM25Retriever.from_documents(docs, k=20)
hybrid = EnsembleRetriever(retrievers=[vector_retriever, bm25], weights=[0.5, 0.5])
```
Note: `BM25Retriever` uses a plain tokenizer. Our code-aware tokenizer (keeps `ND-1042` whole) is better. You can pass
`preprocess_func=` to plug it in.

**Step 5. Reranker**
```python
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

reranker = CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3"), top_n=5)
retriever = ContextualCompressionRetriever(base_compressor=reranker, base_retriever=hybrid)
```

**Step 6. The chain, tying it together**
```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from rag.prompts import SYSTEM_PROMPT, DOCUMENTS_REMINDER

def format_docs(docs):                                   # same job as our format_documents()
    blocks = [f'<document source="{d.metadata["source"]}">\n{d.page_content}\n</document>' for d in docs]
    return "<documents>\n" + "\n\n".join(blocks) + "\n</documents>"

def prefer_current(docs):                                # OUR rule, reused as a Runnable step
    return sorted(docs, key=lambda d: d.metadata.get("superseded", False))

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history"),
    ("human", "{documents}\n\n" + DOCUMENTS_REMINDER + "\n\nQuestion: {question}"),
])

rag_chain = (
    {
        "documents": RunnableLambda(lambda x: x["question"]) | retriever | RunnableLambda(prefer_current) | format_docs,
        "question":  lambda x: x["question"],
        "history":   lambda x: x["history"],
    }
    | prompt
    | llm
    | StrOutputParser()
)

history = []
q = "How many days of annual leave do I get?"
for piece in rag_chain.stream({"question": q, "history": history}):
    print(piece, end="", flush=True)
```
Read it like a pipeline: *question -> retrieve -> reorder -> format -> prompt -> LLM -> string.*
The dict at the start runs its branches **in parallel** and passes the results into the prompt.

**Step 7. Query rewriting as a chain**
```python
from rag.prompts import REWRITE_PROMPT
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", REWRITE_PROMPT),
    ("human", "Conversation:\n{transcript}\nLast message: {question}\nRewritten:"),
])
rewrite_chain = rewrite_prompt | llm | StrOutputParser()
```

**Step 8. Tools**
```python
from langchain_core.tools import tool

@tool
def calculate_expense_approval(amount: float) -> dict:
    """Find who must approve an expense claim of a given amount in BDT, per the Nodi Tech policy.
    Use it only when the user asks who approves a claim and gives an amount."""
    from rag.tools import calculate_expense_approval as impl
    return impl(amount)

llm_with_tools = llm.bind_tools([calculate_expense_approval])
msg = llm_with_tools.invoke("Who approves a BDT 30,000 claim?")
print(msg.tool_calls)          # [{'name': 'calculate_expense_approval', 'args': {'amount': 30000}, ...}]
```
The docstring becomes the tool description, and the type hints become the JSON schema (what we wrote by hand in `TOOLS`).

**Step 9. Branching (small talk, routing) as a graph**
In LCEL you can use `RunnableBranch`, but once you have *conditions* (small talk? has number? history?), the modern answer is **LangGraph**:
each step is a node that reads/writes a shared state dict, edges decide what runs next. Our `ask_steps` generator is already a hand-made version of that.
```
START -> small_talk? --yes--> fixed_reply -> END
                     └-no--> rewrite -> retrieve -> (has number?) -> tool -> answer -> END
```

### 3.5 Honest advice: should we switch this project to LangChain?

The project owner already decided **"no LangChain"** (recorded in the project plan), and that was a good call for *learning*:

- **Pros of LangChain:** less glue code; swap Ollama for OpenAI/Claude in one line; huge ecosystem (loaders, vector stores); LangSmith tracing;
  everyone in the industry recognises it; LangGraph is excellent for agents.
- **Cons:** extra abstraction layers make bugs harder to trace; APIs change often between versions (imports above may shift);
  hides the exact prompt and ordering, which matters a lot on a 4B model, where *one extra sentence changed 19 answers*; adds dependencies on a 16 GB / low-disk laptop.
- **My recommendation:** keep this project as is. It runs, it is measured (retrieval 36/36, answers ~88-95%) and you understand every line.
  **Use LangChain in a *separate* experiment** (copy the Part 3.4 code into `experiments/langchain_rag.py`), run the same `eval/eval_questions.csv`,
  and compare. That teaches you the library *and* gives real evidence instead of opinion.

---

## Part 4. Practice path (do these in order)

1. **See the flow live.** Run the server (`.venv/bin/uvicorn rag.api:app`), open http://127.0.0.1:8000, ask a question, watch the flow chart panel.
2. **See the chunks.** `.venv/bin/python -m scripts.ingest --show`, read how a Markdown file became chunks.
3. **Compare the searches.** `scripts/search.py` lets you run `vector`, `bm25`, `hybrid`, `rerank` stages separately. Ask for `ND-3005` and see which stage wins.
4. **Break it on purpose** (then revert): set `TOP_K = 1`; remove `prefer_current`; set `temperature` to 1. Run the evals; see what changes.
5. **LangChain hello world:** `prompt | llm | StrOutputParser()` with no retrieval.
6. **Add retrieval** (Steps 2-3), then hybrid (4), then rerank (5), then history (6), then a tool (8).
7. **Compare** the LangChain version against `eval/eval_questions.csv`.
8. **Next topics:** LangGraph agents, LangSmith tracing, RAGAS evaluation, metadata filtering ("only IT documents"), feedback buttons.

---

## Part 5. Glossary

| Term | Meaning |
|---|---|
| **LLM** | Model that predicts the next token |
| **Token** | A word piece (~4 characters of English). Limits and speed are counted in tokens |
| **Context window** | Max tokens the model sees at once (here 8192) |
| **Hallucination** | Fluent but invented answer |
| **RAG** | Retrieve relevant text, then generate with it in the prompt |
| **Embedding / vector** | List of numbers representing meaning |
| **Cosine similarity** | Angle-based closeness of two vectors |
| **Vector DB** | Database for nearest-vector search (Qdrant) |
| **Chunk** | Piece of a document stored and searched as a unit |
| **BM25** | Keyword-ranking algorithm |
| **Hybrid search** | Vector + keyword together |
| **RRF** | Rank-based merge of several result lists |
| **Cross-encoder / reranker** | Model scoring a (question, chunk) pair jointly |
| **Quantization** | Storing weights in fewer bits to shrink the model (q4 = 4-bit) |
| **Prompt injection** | Malicious instructions hidden in data the LLM reads |
| **Function calling / tool use** | Model requests a function; your code runs it |
| **Grounding** | Forcing answers to rest on supplied documents |
| **LCEL** | LangChain's `|` pipe syntax |
| **Runnable** | Any LangChain part with `invoke / stream / batch` |
| **LangGraph** | LangChain's library for stateful, branching/looping workflows |
| **hit@k / MRR** | Retrieval metrics: right source in top k / how high it ranked |
| **LLM-as-judge** | Using an LLM to grade answers |

---

*Source of truth for numbers (kept in sync with the code): 20 candidates per search, top 5 to the LLM, RRF k=60, chunk max 1500 chars,
memory 6 turns, context 8192 tokens, temperature 0. See `rag/config.py`, `rag/retrieval.py`, `rag/chat.py`, `rag/llm.py`.*
