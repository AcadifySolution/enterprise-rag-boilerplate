import re
import uuid
from typing import Any, Dict, List

import tiktoken

from app.core.config import settings


class SemanticChunker:
    """
    Partitions documents into bounded, overlapping Unicode-safe token windows.
    """

    def __init__(
        self, chunk_size: int = None, chunk_overlap: int = None, similarity_threshold: float = 0.25
    ):
        self.chunk_size = settings.CHUNK_SIZE if chunk_size is None else chunk_size
        self.chunk_overlap = settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
        if self.chunk_size <= 0 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
        self.similarity_threshold = similarity_threshold
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = None

    def count_tokens(self, text: str) -> int:
        """
        Counts tokens, using conservative UTF-8 byte bounds if encoding is unavailable.
        """
        if self.tokenizer:
            return len(self.tokenizer.encode(text, disallowed_special=()))
        return len(text.encode("utf-8"))

    def _get_bow(self, text: str) -> Dict[str, int]:
        """
        Extracts lowercase word counts for term-frequency similarity modeling.
        """
        words = re.findall(r"\w+", text.lower())
        vector = {}
        for w in words:
            vector[w] = vector.get(w, 0) + 1
        return vector

    def _cosine_similarity(self, vec1: Dict[str, int], vec2: Dict[str, int]) -> float:
        """
        Calculates cosine similarity between bag-of-words representation vectors.
        """
        if not vec1 or not vec2:
            return 0.0
        intersection = set(vec1.keys()) & set(vec2.keys())
        dot_product = sum(vec1[w] * vec2[w] for w in intersection)

        sum1 = sum(v**2 for v in vec1.values())
        sum2 = sum(v**2 for v in vec2.values())
        denominator = (sum1 * sum2) ** 0.5

        if not denominator:
            return 0.0
        return dot_product / denominator

    def chunk_node(self, node: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Splits a single node's text by detecting thematic shifts and token overflow.
        """
        text = node["text"]
        if not text.strip():
            return []
        # Split only at Unicode character boundaries: decoding sliced token IDs can
        # corrupt multibyte characters. Count each complete candidate with the encoder.
        chunks = []
        start = 0
        while start < len(text):
            end = start
            low, high = start + 1, min(len(text), start + self.chunk_size * 8)
            while low <= high:
                pos = (low + high) // 2
                if self.count_tokens(text[start:pos]) <= self.chunk_size:
                    end = pos
                    low = pos + 1
                else:
                    high = pos - 1
            if end == start:
                raise ValueError("chunk_size cannot represent a single input character")
            chunks.append(text[start:end])
            if end == len(text):
                break
            overlap_start = end
            low, high = start + 1, end
            while low <= high:
                pos = (low + high) // 2
                if self.count_tokens(text[pos:end]) <= self.chunk_overlap:
                    overlap_start = pos
                    high = pos - 1
                else:
                    low = pos + 1
            start = overlap_start

        return [
            {
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{node['id']}:chunk:{idx}:{chunk_text}")),
                "text": chunk_text,
                "metadata": {
                    **node["metadata"],
                    "parent_chunk_id": node["id"],
                    "chunk_index": idx,
                    "token_count": self.count_tokens(chunk_text),
                },
            }
            for idx, chunk_text in enumerate(chunks)
        ]
