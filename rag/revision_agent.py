"""Revise a draft once using verified issues and stable source numbers."""
from dataclasses import asdict, dataclass

from rag.answer_agent import AnswerAgent, AnswerDraft
from rag.verification_agent import StructuredVerifier, VerificationResult


@dataclass(frozen=True)
class RevisionResult:
    draft: AnswerDraft
    changes: tuple[str, ...] = ()
    needs_search: bool = False
    query: str | None = None


class AnswerRevisionAgent:
    def __init__(self, model: StructuredVerifier) -> None:
        self.model = model

    def revise(
        self, question: str, draft: AnswerDraft, review: VerificationResult,
    ) -> RevisionResult:
        if not question.strip():
            raise ValueError('Введите исходный вопрос.')
        if review.decision == 'answer':
            return RevisionResult(draft)
        if review.decision == 'search':
            if not review.query or not review.query.strip():
                raise ValueError('Для дополнительного поиска нужен запрос.')
            return RevisionResult(draft, needs_search=True, query=review.query)
        if review.decision != 'revise' or not review.issues:
            raise ValueError('Для исправления нужны замечания проверки.')
        allowed = {hit.chunk.id for hit in draft.sources.values()}
        if any(set(issue.source_ids) - allowed for issue in review.issues):
            raise ValueError('Замечание ссылается на отсутствующий источник.')
        data = {
            'question': question, 'draft': draft.text,
            'issues': [asdict(issue) for issue in review.issues],
            'sources': [
                {'number': number, **asdict(hit.chunk)}
                for number, hit in draft.sources.items()
            ],
        }
        result = self.model.structured(
            'Исправь черновик по замечаниям проверки. Дополни пропущенное только '
            'из источников, исправь ошибки, убери неподтверждённые утверждения. '
            'Сохраняй номера [N] из поля number. После каждого фактического '
            'утверждения поставь ссылку. Не выдумывай факты и номера. '
            'Верни JSON {"text":"исправленный ответ", "changes":["изменение"], '
            '"needs_search":false,"query":null}. Если источников недостаточно, '
            'верни needs_search=true и непустой уточнённый query, оставив text '
            'равным исходному черновику, changes=[].', data,
        )
        if not isinstance(result, dict):
            raise ValueError('Ожидался JSON-объект исправления.')
        text, changes = result.get('text'), result.get('changes')
        needs_search, query = result.get('needs_search'), result.get('query')
        if (not isinstance(text, str) or not text.strip()
                or not isinstance(changes, list)
                or any(not isinstance(c, str) or not c.strip() for c in changes)
                or type(needs_search) is not bool):
            raise ValueError('Некорректный результат исправления.')
        if needs_search:
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 4000:
                raise ValueError('Не получен запрос для дополнительного поиска.')
            return RevisionResult(draft, needs_search=True, query=query.strip())
        if query is not None:
            raise ValueError('Запрос допустим только при дополнительном поиске.')

        class RevisedResponse:
            def post(self, path, payload):
                return {'choices': [{'finish_reason': 'stop',
                                     'message': {'content': text}}]}

        # Reuse the team's citation validation and stable numbering contract.
        revised = AnswerAgent(RevisedResponse()).draft(
            question, list(draft.sources.values()),
            source_numbers=draft.source_numbers,
        )
        return RevisionResult(revised, tuple(changes))
