# How LangChain works in this project (a guide for beginners)

You do not need to know LangChain, or even much Python, to read this. Every idea is explained from zero,
and every idea is tied to real code in this project.

Files you will see mentioned:

| File | What it is |
|---|---|
| `rag/lc_parts.py` | The small LangChain building blocks (models, prompts, retrievers, tool, memory) |
| `rag/lc_engine.py` | The "manager" that puts the blocks in order and answers a question |
| `rag/chat.py` | The **old** engine written without LangChain (still there, for comparison) |
| `static/index.html` | The web page, with the two animated views side by side |

---

## 1. What is LangChain? (the 30 second version)

Think of a **kitchen**.

* The **LLM** (qwen3.5 running in Ollama) is the **chef**. It is smart, but it only cooks what you hand it.
* **LangChain** is the **kitchen manager and the equipment**. It fetches ingredients, writes the order slip
  in the exact format the chef likes, passes the plate to the waiter, and remembers what the customer
  ordered earlier.

LangChain is **a Python library**: a collection of ready-made, standard "Lego bricks" for apps that talk to
an LLM. The bricks snap together because they all follow the same rules.

> **Important:** LangChain does **not** make the AI smarter. The answers come from the same model with the
> same documents. LangChain only gives you a tidy, standard way to wire the pieces together.
> In our timing test, LangChain's own code took about 13 ms while the LLM took about 15 seconds.

### Why use it at all?

* Swap a part without rewriting everything (change Ollama for another model by changing one line).
* Standard names that every LLM developer knows (`prompt`, `retriever`, `tool`, `chain`).
* Built-in extras: streaming, callbacks (we use them to feed the web UI), tool calling, memory.

### Is it required?

No. The same chatbot works **without** LangChain (`RAG_ENGINE=classic`). This branch exists so you can
compare both and learn what LangChain really does.

---

## 2. Yes, it is all Python

There is no special language. LangChain is installed like any Python package. These three are pinned in
`requirements.txt`:

| Package | What it gives us |
|---|---|
| `langchain-core` | The main bricks: prompts, messages, parsers, retrievers, tools, memory |
| `langchain-ollama` | Bricks that talk to **Ollama**: `ChatOllama` (chat model) and `OllamaEmbeddings` |
| `langchain-classic` | Older helpers, we use `EnsembleRetriever` from it |

How the code uses it, in one line each:

```python
from langchain_ollama import ChatOllama, OllamaEmbeddings     # the models
from langchain_core.prompts import ChatPromptTemplate         # fill-in-the-blanks prompts
from langchain_core.output_parsers import StrOutputParser     # message -> plain text
from langchain_core.retrievers import BaseRetriever           # "something that finds documents"
from langchain_core.tools import tool                         # let the model call a Python function
from langchain_core.chat_history import InMemoryChatMessageHistory  # memory
```

Where the app picks the engine (`rag/api.py`, at startup): if `RAG_ENGINE` is `langchain` (default on
this branch) it builds `LangChainChatEngine`, otherwise the old `ChatEngine`.

---

## 3. What happens when someone asks a question

Here is the whole journey. **LangChain is always the first to touch the question, and it calls the AI models
only when it needs them.**

```
 User question
      │
 1. LangChain  ─ remembers the chat so far (memory)
 2. LangChain  ─ (follow-up only) fills a prompt  ──►  LLM rewrites the question
 3. LangChain  ─ asks Embedding model for numbers ──►  Qdrant finds similar chunks   (search by MEANING)
 4. LangChain  ─ keyword retriever (BM25)                                            (search by WORDS)
 5. LangChain  ─ merges both lists (EnsembleRetriever, RRF)
 6. LangChain  ─ asks Reranker model to pick the best 5
 7. LangChain  ─ puts "current" documents before "old" ones
 8. LangChain  ─ (if there is a number) LLM asks for the calculator ──► LangChain runs the tool
 9. LangChain  ─ fills the BIG prompt (rules + memory + documents + question)
10. LLM        ─ writes the answer, LangChain streams it word by word to the screen
11. LangChain  ─ saves the question and answer to memory
```

The "Who works when" card in the web UI shows exactly this list, live, for your real question.

Now each piece in detail.

---

## 4. The building blocks, one by one

### 4.1 The chat model: `ChatOllama`

**What:** A Python object that stands for "the LLM". You give it messages, it gives back a message.

```python
def make_chat_model(model: str = config.LLM_MODEL) -> ChatOllama:
    return ChatOllama(model=model, base_url=config.OLLAMA_HOST, reasoning=llm._think(model))
```

`ChatOllama` talks to Ollama on your laptop. No internet, no API key.

**Options.** We want temperature 0 (same question, same answer), a certain context size, etc. LangChain lets
us attach those once with `.bind(...)`:

```python
def with_options(chat_model):
    return chat_model.bind(options=llm.CHAT_OPTIONS)
```

### 4.2 The embedding model: `OllamaEmbeddings`

**What is an embedding?** A computer cannot compare meanings, but it can compare numbers. An embedding model
(bge-m3) turns a sentence into **1024 numbers** so that sentences with similar meaning get similar numbers.

* "How many leave days do I get?" and "What is the annual leave policy?" → very similar numbers.
* "Where is the office?" → very different numbers.

```python
OllamaEmbeddings(model="bge-m3", base_url=config.OLLAMA_HOST)
```

**Our small extra, `MemoEmbeddings`.** The UI first embeds the question to show you the vector, and the
retriever needs the same vector a moment later. `MemoEmbeddings` remembers recent answers (`lru_cache`), so
the model runs **once** instead of twice.

### 4.3 Prompts: `ChatPromptTemplate`

**What is a prompt template?** A form with blanks. You write it once, then fill the blanks for every question.

Here is the main answer prompt from `rag/lc_parts.py`:

```python
ANSWER_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    SystemMessage(SYSTEM_PROMPT),                       # the rules for the bot (fixed text)
    MessagesPlaceholder("history"),                     # <- the last 6 turns of chat go here
    ("human", "{documents}\n\n{reminder}\n\n{question_block}"),   # <- blanks to fill
    MessagesPlaceholder("tool_messages", optional=True),          # <- tool result, if any
])
```

Reading it top to bottom, this is exactly what the LLM sees:

1. **System message**: the bot's rules ("answer only from the documents, be polite…").
2. **History**: earlier user and assistant messages.
3. **Human message**: the retrieved documents, a reminder, and the question.
4. **Tool messages**: the calculator result, only if it was used.

`{documents}` and `{question_block}` are **variables**. `MessagesPlaceholder` is a slot that takes a **list of
messages** instead of one piece of text.

> Why `SystemMessage(...)` and not a plain string? Our rules contain `{ }` characters. A template would think
> they are blanks to fill. A `SystemMessage` object is taken literally.

### 4.4 The output parser: `StrOutputParser`

The LLM returns a **message object** (it has text, token counts and more). Usually we only want the text.
`StrOutputParser` pulls out just the text. It is tiny but it is what makes the next section work.

### 4.5 Chains and the `|` pipe (LCEL)

This is **the** core LangChain idea, so slow down here.

LangChain calls every brick a **Runnable**. Every Runnable has the same buttons:

* `.invoke(input)`: run it and give me the final result
* `.stream(input)`: run it and give me the result piece by piece

When all bricks share the same buttons, you can join them with the **pipe `|`** (like a Unix pipe, or a
factory conveyor belt). The output of one becomes the input of the next:

```python
def answer_chain(chat_model):
    return ANSWER_PROMPT_TEMPLATE | with_options(chat_model) | parser
```

Read it as:

```
 variables ──► [ prompt form ] ──► [ LLM ] ──► [ text parser ] ──► plain text
   (dict)        fills blanks      thinks       takes the text
```

That pipe style is called **LCEL** (LangChain Expression Language). A **chain** is just a pipe like this.

Use it in the app:

```python
for piece in self.answerer.stream(variables):   # one small piece of text at a time
    yield piece                                  # sent straight to the browser
```

Same trick for the **rewrite chain** (turns "what about sick leave?" into a full standalone question):

```python
def rewrite_chain(chat_model):
    return REWRITE_PROMPT_TEMPLATE | with_options(chat_model) | parser
```

### 4.6 Documents and Retrievers

A **`Document`** is just *text + a label card* (metadata). It is how every LangChain search returns results.

A **retriever** is anything that takes a question and returns a list of Documents. We wrote two, by
extending `BaseRetriever` and filling in one method:

**Search by meaning (Qdrant, vector database):**

```python
class QdrantChunkRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager):
        vector = self.embeddings.embed_query(query)                       # question -> 1024 numbers
        hits = self.store.query_points(self.collection, query=vector, limit=self.k).points
        return [to_document(self.chunks[hit.payload["chunk_id"]], hit.score) for hit in hits]
```

**Search by words (BM25, classic keyword search):**

```python
class BM25ChunkRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunk_ids, scores), key=lambda p: p[1], reverse=True)
        return [to_document(self.chunks[cid], float(score)) for cid, score in ranked[: self.k] if score > 0]
```

Why two searches? Meaning search finds "annual leave" when you typed "vacation". Keyword search is better at
exact things like "BDT 30,000" or a policy code. Using **both** catches more.

> Qdrant and BM25 themselves are **not** LangChain. They are separate tools. LangChain only wraps them in a
> standard shape (`BaseRetriever`) so they plug into the same pipeline.

### 4.7 Merging the two lists: `EnsembleRetriever` (RRF)

Now we have two ranked lists. How do we merge them fairly? **Reciprocal Rank Fusion (RRF)**: each chunk gets
points from every list it appears in, `1 / (60 + rank)`. High up in both lists = big total.

```python
def make_ensemble(vector, keyword):
    return EnsembleRetriever(retrievers=[vector, keyword], weights=[1, 1], c=RRF_K, id_key="chunk_id")
```

`c=60` is the RRF constant, `weights=[1, 1]` means both lists count equally. There is a test in
`tests/test_langchain.py` that checks LangChain's merge gives the **same order** as our hand-written RRF.

### 4.8 The reranker: `BaseDocumentCompressor`

Merging gives about 20 candidate chunks. A **cross-encoder** model (bge-reranker-v2-m3) now reads the
question **together with each chunk** and gives a careful score. Slower but much more accurate. We keep the
best 5.

```python
class CrossEncoderReranker(BaseDocumentCompressor):
    def compress_documents(self, documents, query, callbacks=None):
        scores = self.reranker.score(query, [d.page_content for d in documents])
        ...
        return sorted(rescored, key=lambda d: d.metadata["score"], reverse=True)[: self.top_n]
```

### 4.9 `RunnableLambda`: turning any function into a brick

Not everything we need is a ready-made class. `RunnableLambda` wraps a normal Python function so it gets the
same `.invoke()` buttons and shows up in the pipeline (and in the UI trace):

```python
self.prefer_current = RunnableLambda(prefer_current_documents, name="prefer_current")
```

`prefer_current_documents` puts chunks from the *current* policy before chunks of *superseded* (old) ones.

### 4.10 Tools: letting the model use a calculator

LLMs are bad at exact rules and arithmetic, so we give it a **tool**: a normal Python function.

```python
class ExpenseArgs(BaseModel):
    amount: float = Field(description="The claim amount in BDT")

@tool("calculate_expense_approval", args_schema=ExpenseArgs, description=...)
def expense_approval_tool(amount: float) -> str:
    return run_tool("calculate_expense_approval", {"amount": amount})
```

How it flows (only when the question contains a digit):

1. `chat_model.bind_tools([expense_approval_tool])` shows the model the tool's name and description.
2. The model replies: *"please call `calculate_expense_approval` with `amount=30000`"*. It does **not** run
   anything itself. It only asks.
3. **Our code** runs the Python function and wraps the result in a `ToolMessage`.
4. That message is added to the big prompt (the `tool_messages` slot), and the model writes the final
   answer using the real result.

The model decides; **your code** executes. That is the safe, standard pattern.

### 4.11 Memory: `InMemoryChatMessageHistory`

LLMs have no memory. Every request starts blank. So **we** store past messages and paste them into the
`history` slot of the prompt each time.

```python
class LCChatSession(ChatSession):
    def __init__(self, max_turns=MAX_TURNS):
        super().__init__(max_turns)
        self.history = InMemoryChatMessageHistory()

    def add(self, question, answer):
        super().add(question, answer)
        self.history.add_user_message(question)
        self.history.add_ai_message(answer)
        self.history.messages = self.history.messages[-2 * self.turns.maxlen:]   # keep the last 6 turns
```

"In memory" means it lives in the server's RAM: restart the server and it is gone.
You may see a deprecation warning: LangChain now prefers a newer tool called LangGraph for memory. It still
works fine; we kept the simple version for learning.

### 4.12 Callbacks: how the web UI knows what LangChain did

LangChain can **announce** every step it takes (a chain starts, a model call ends, a retriever finishes…).
You listen by writing a **callback handler**. Ours is `RunTracer`:

```python
class RunTracer(BaseCallbackHandler):
    def on_chain_start(...):     # LangChain: "a chain just started"
    def on_retriever_end(...):   # LangChain: "a search finished, with N documents"
    def on_llm_end(...):         # LangChain: "the model finished", we also read the token counts
```

It records the **name, type, milliseconds and token counts** of every run. Those go to the browser together
with each step, which is how the LangChain panel can show "who worked and for how long".

You attach it like this: `chain.invoke(input, {"callbacks": [tracer]})`.

---

## 5. The manager: `LangChainChatEngine` (`rag/lc_engine.py`)

All the bricks above are built once in `__init__`:

```python
self.rewriter = rewrite_chain(chat_model)          # prompt | llm | parser
self.answerer = answer_chain(chat_model)           # prompt | llm | parser
self.embed = RunnableLambda(embeddings.embed_query)
self.vector_retriever = QdrantChunkRetriever(...)
self.bm25_retriever = BM25ChunkRetriever(...)
self.ensemble = make_ensemble(self.vector_retriever, self.bm25_retriever)
self.rerank = RunnableLambda(...)
self.prefer_current = RunnableLambda(prefer_current_documents)
self.tool_model = with_options(chat_model.bind_tools([expense_approval_tool]))
```

Then `ask_steps()` runs them **in order** for each question. It is a *generator*: it `yield`s a "step" event
after every stage, so the browser can animate each stage as soon as it finishes instead of waiting for the
whole answer.

```
receive → (small talk? reply instantly) → rewrite → embed → vector → bm25 → rrf → rerank → current
        → tool → prompt → answer (streamed) → done
```

Each step event carries the same data as the old engine **plus** an extra `"lc"` field:
which LangChain components did the work, a short code sample, and the runs the tracer recorded. That
`"lc"` field is what the right-hand LangChain panel displays.

### Small talk skips LangChain models completely

"hi" or "thanks" gets a fixed reply from plain Python (`small_talk_reply`). No search, no LLM. Not
everything needs AI.

---

## 6. Which parts are LangChain and which are not?

| Job | Tool used | LangChain? |
|---|---|---|
| Run the LLM | `ChatOllama` | Yes |
| Turn text into numbers | `OllamaEmbeddings` | Yes |
| Fill-in-the-blank prompts | `ChatPromptTemplate`, `MessagesPlaceholder` | Yes |
| Take text out of the reply | `StrOutputParser` | Yes |
| Join steps with `\|` | LCEL / Runnables | Yes |
| Wrap searches in a standard shape | `BaseRetriever`, `Document` | Yes |
| Merge two result lists | `EnsembleRetriever` | Yes |
| Choose the best chunks | `BaseDocumentCompressor` | Yes (shape); the model is bge-reranker |
| Let the model call a function | `@tool`, `bind_tools`, `ToolMessage` | Yes |
| Chat memory | `InMemoryChatMessageHistory` | Yes |
| Report what happened | `BaseCallbackHandler` | Yes |
| Store and search vectors | Qdrant | **No** (wrapped by our retriever) |
| Keyword search | BM25 (`rank_bm25`) | **No** (wrapped by our retriever) |
| Reading and chunking documents | `rag/chunking.py` | **No** |
| Small-talk replies, Bangla handling | `rag/prompts.py` | **No** |
| Web server and streaming | FastAPI | **No** |
| The actual AI models | Ollama (qwen3.5, bge-m3, reranker) | **No** (LangChain calls them) |

So LangChain is the **glue**. The heavy lifting is done by Ollama, Qdrant and BM25.

---

## 7. A tiny stand-alone example (run it yourself)

This is the smallest possible LangChain program using the same ideas. Save as `hello_chain.py` in the
project root and run `python hello_chain.py` (Ollama must be running):

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOllama(model="qwen3.5:4b-q4_K_M", temperature=0)   # the model name this project uses (see rag/config.py)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly assistant. Answer in one short sentence."),
    ("human", "Explain {topic} to a {audience}."),
])

chain = prompt | llm | StrOutputParser()      # the pipe: form -> LLM -> text

print(chain.invoke({"topic": "a database", "audience": "Flutter developer"}))

for piece in chain.stream({"topic": "an API", "audience": "child"}):   # streaming version
    print(piece, end="", flush=True)
```

Change `topic` and `audience` and you changed the blanks. That is the whole "prompt template" idea.

---

## 8. How the web UI shows all of this

* **Left (Pipeline view):** the original animation: every stage lights up and shows its data.
* **Right (LangChain view):** the same stages, but showing *which LangChain brick* did the job, the code,
  and the real runs and timings.
* **"Who works when":** a numbered list, in the real order, with a colored badge for each worker
  (LangChain, LLM, Embedding model, Reranker, Qdrant) and a bar showing who used how much time.

Open `/api/engine` in the browser to see which engine is active and the LangChain versions.

---

## 9. Switching between the two engines

```bash
# LangChain (default on this branch)
uvicorn rag.api:app --port 8765

# the original, no LangChain
RAG_ENGINE=classic uvicorn rag.api:app --port 8765
```

Ask the same question on both and compare the answers and the speed. You should see the same answers and a
tiny time difference, which proves LangChain is organisation, not intelligence.

---

## 10. Glossary

| Word | Plain meaning |
|---|---|
| **LLM** | The language model, the "chef" that writes text |
| **Prompt** | The text you hand the LLM |
| **Template** | A prompt with blanks `{like_this}` |
| **Chain** | Several bricks joined with `\|` |
| **LCEL** | The `\|` syntax for building chains |
| **Runnable** | Any brick with `.invoke()` and `.stream()` |
| **Embedding** | A list of numbers that represents the meaning of a text |
| **Vector database** | A database (Qdrant) that finds the closest numbers |
| **Chunk** | A small piece of a document, so search can be precise |
| **Retriever** | Anything that returns relevant documents for a question |
| **BM25** | Classic keyword scoring (rare words count more) |
| **RRF** | The method that merges two ranked lists fairly |
| **Reranker / cross-encoder** | A careful second judge that re-scores candidates |
| **RAG** | Retrieval-Augmented Generation: search first, then answer from what you found |
| **Tool** | A Python function the model may ask you to run |
| **Callback** | A listener that LangChain notifies at every step |
| **Streaming** | Sending the answer a few words at a time |
| **Token** | A word-piece; the unit models count and bill in |

---

## 11. Where to read the real code (in this order)

1. `rag/lc_parts.py`: the bricks, top to bottom (about 280 lines)
2. `rag/lc_engine.py`: `LangChainChatEngine.__init__`, then `ask_steps`
3. `tests/test_langchain.py`: small examples of each brick behaving, easiest way to see inputs and outputs
4. `rag/chat.py`: the old engine, to compare the same logic **without** LangChain
