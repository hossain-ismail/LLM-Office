"""Cross-encoder reranker: reads the question and a chunk together and scores their relevance."""
from rag import config  # loads .env first, so HF_HUB_OFFLINE applies before Hugging Face libraries import

import torch
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str = config.RERANK_MODEL):
        on_mps = torch.backends.mps.is_available()
        self.model = CrossEncoder(
            model_name,
            device="mps" if on_mps else "cpu",
            max_length=512,
            # Half precision halves memory (~2.3 GB -> ~1.1 GB) on the Apple GPU.
            model_kwargs={"dtype": torch.float16} if on_mps else {},
        )

    def score(self, question: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the question, between 0 and 1."""
        if not texts:
            return []
        return self.model.predict([(question, text) for text in texts]).tolist()
