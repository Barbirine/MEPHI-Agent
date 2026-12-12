"""Search the PDF index and accumulate results for one question."""
from collections import defaultdict
from dataclasses import dataclass

from rag.models import Hit
from rag.retriever import Retriever


@dataclass(frozen=True)
class SearchAttempt:
    query: str
    hits: tuple[Hit, ...]


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[Hit, ...]
    attempts: tuple[SearchAttempt, ...]


class RetrievalAgent:
    def __init__(self, retriever: Retriever, *, max_retries: int = 1) -> None:
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError('Лимит повторных поисков должен быть целым числом от 0.')
        self.retriever = retriever
        self.max_retries = max_retries

    def search(self, query: str, *, previous: SearchResult | None = None) -> SearchResult:
        """Pass the latest result as previous to refine the same search."""
        attempts = previous.attempts if previous is not None else ()
        if len(attempts) > self.max_retries:
            raise ValueError(f'Достигнут лимит повторных поисков: {self.max_retries}.')

        query = query.strip()
        hits = tuple(self.retriever.retrieve(query))
        attempts += (SearchAttempt(query, hits),)

        # Reciprocal rank fusion combines rankings while Hit.score remains cosine similarity.
        ranks: dict[str, float] = defaultdict(float)
        best_hits: dict[str, Hit] = {}
        for attempt in attempts:
            for rank, hit in enumerate(attempt.hits, 1):
                chunk_id = hit.chunk.id
                ranks[chunk_id] += 1 / (60 + rank)
                if chunk_id not in best_hits or hit.score > best_hits[chunk_id].score:
                    best_hits[chunk_id] = hit
        ordered_ids = sorted(ranks, key=ranks.__getitem__, reverse=True)
        return SearchResult(tuple(best_hits[chunk_id] for chunk_id in ordered_ids), attempts)
