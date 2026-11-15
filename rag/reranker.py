"""Cross-encoder reranker: reads the question and a chunk together and scores their relevance."""
from rag import config  # loads .env first, so HF_HUB_OFFLINE applies before Hugging Face libraries import

import torch
from sentence_transformers import CrossEncoder


MAX_LENGTH = 512  # tokens per (question, chunk) pair; longer pairs are cut


class Reranker:
    def __init__(self, model_name: str = config.RERANK_MODEL):
        self.max_length = MAX_LENGTH
        on_mps = torch.backends.mps.is_available()
        self.model = CrossEncoder(
            model_name,
            device="mps" if on_mps else "cpu",
            max_length=MAX_LENGTH,
            # Half precision halves memory (~2.3 GB -> ~1.1 GB) on the Apple GPU.
            model_kwargs={"dtype": torch.float16} if on_mps else {},
        )

    def tokenize(self, text: str) -> list[str]:
        """The pieces the model reads, e.g. ["▁How", "▁many", "▁days"]. bge-m3 uses the same
        tokenizer (XLM-RoBERTa), so this is also how the embedding model sees the question."""
        return self.model.tokenizer.tokenize(text)

    def count_tokens(self, question: str, texts: list[str]) -> list[int]:
        """Tokens in each (question, text) pair as the model reads it, before cutting at max_length."""
        encoded = self.model.tokenizer([question] * len(texts), texts, truncation=False, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def score(self, question: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the question, between 0 and 1."""
        if not texts:
            return []
        return self.model.predict([(question, text) for text in texts]).tolist()
