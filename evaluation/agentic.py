"""One bounded planning step followed by up to two additional searches."""
from rag.retrieval_agent import RetrievalAgent, SearchAttempt


class PlannedRetriever:
    def __init__(self, base, chat):
        self.base = base
        self.chat = chat
        self.agent = RetrievalAgent(base, max_retries=2)
        self.trace = {}

    def retrieve(self, question):
        self.trace = {}
        result = self.agent.search(question)
        self.trace = {'initial_ids': [hit.chunk.id for hit in result.hits],
                      'rankings': [], 'attempts': []}
        self._record_attempt(result.attempts[0])
        plan = self.chat.structured(
            'Реши, достаточно ли найденных фрагментов для ответа. Если да, верни '
            '{"queries":[]}. Иначе предложи до двух коротких запросов к индексу, '
            'включая английские термины для поиска по английским материалам. '
            'Не отвечай на вопрос.', {'question': question, 'found': [h.chunk.text for h in result.hits]})
        queries = plan.get('queries')
        if not isinstance(queries, list) or len(queries) > 2 or any(
                not isinstance(q, str) or not 1 <= len(q.strip()) <= 4000 for q in queries):
            raise ValueError('Некорректный план повторного поиска')
        self.trace['queries'] = queries
        for query in dict.fromkeys(q.strip() for q in queries):
            if query != result.attempts[0].query:
                result = self.agent.search(query, previous=result)
                self._record_attempt(result.attempts[-1])
        return list(result.hits[:self.base.top_k])

    def _record_attempt(self, attempt: SearchAttempt) -> None:
        chunk_ids = [hit.chunk.id for hit in attempt.hits]
        self.trace['rankings'].append(chunk_ids)
        self.trace['attempts'].append({'query': attempt.query, 'chunk_ids': chunk_ids})
