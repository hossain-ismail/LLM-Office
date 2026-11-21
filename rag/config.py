"""Project paths and settings. Values can be overridden in .env (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "eval"
STORAGE_DIR = PROJECT_ROOT / "storage"

load_dotenv(PROJECT_ROOT / ".env")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b-q4_K_M")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))
RAG_ENGINE = os.getenv("RAG_ENGINE", "langchain")  # "langchain" (LangChain pipeline) or "classic" (hand-written)
