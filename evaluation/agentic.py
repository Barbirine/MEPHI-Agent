"""One bounded planning step followed by up to two additional searches."""
from collections import defaultdict


class PlannedRetriever:
    def __init__(self, base, chat):
        self.base = base
        self.chat = chat
        self.trace = {}

    def retrieve(self, question):
        self.trace = {}
        initial = self.base.retrieve(question)
        self.trace = {'initial_ids': [h.chunk.id for h in initial]}
        plan = self.chat.structured(
            'Реши, достаточно ли найденных фрагментов для ответа. Если да, верни '
            '{"queries":[]}. Иначе предложи до двух коротких запросов к индексу, '
            'включая английские термины для поиска по английским материалам. '
            'Не отвечай на вопрос.', {'question': question, 'found': [h.chunk.text for h in initial]})
        queries = plan['queries']
        if not isinstance(queries, list) or len(queries) > 2 or any(
                not isinstance(q, str) or not 1 <= len(q.strip()) <= 4000 for q in queries):
            raise ValueError('Некорректный план повторного поиска')
        self.trace['queries'] = queries
        rankings = [initial] + [self.base.retrieve(q) for q in dict.fromkeys(queries)]
        self.trace['rankings'] = [[h.chunk.id for h in hits] for hits in rankings]
        # Reciprocal rank fusion keeps scores comparable across different queries.
        ranks = defaultdict(float)
        hits = {}
        for ranking in rankings:
            for rank, hit in enumerate(ranking, 1):
                ranks[hit.chunk.id] += 1 / (60 + rank)
                hits.setdefault(hit.chunk.id, hit)
        return [hits[key] for key in sorted(ranks, key=ranks.get, reverse=True)[:self.base.top_k]]
