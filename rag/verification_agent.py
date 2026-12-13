"""Check retrieved evidence before drafting and review a draft before revision."""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from rag.answer_agent import AnswerDraft
from rag.chat_provider import ChatProvider
from rag.gigachat_client import GigaChatClient
from rag.models import Hit


class StructuredVerifier(Protocol):
    def structured(self, instruction: str, data: dict) -> dict: ...


@dataclass(frozen=True)
class VerificationIssue:
    claim: str
    comment: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class VerificationResult:
    decision: Literal['answer', 'search', 'revise']
    issues: tuple[VerificationIssue, ...] = ()
    query: str | None = None


class GigaChatVerifier:
    """Request JSON in the prompt using the team's GigaChat client."""

    structured = ChatProvider.structured

    def __init__(self, client: GigaChatClient, model: str = 'GigaChat-2') -> None:
        self.client, self.model = client, model

    def post(self, path, payload):
        return self.client.post(path, {
            'model': self.model, 'messages': payload['messages'],
            'max_tokens': 1800, 'stream': False,
        })


_RESULT_FORMAT = (
    ' Верни объект {"decision":"answer|search|revise","issues":'
    '[{"claim":"утверждение или пропущенная часть вопроса",'
    '"comment":"конкретное замечание","source_ids":["id"]}],"query":null}. '
    'Используй только переданные постоянные id фрагментов. Если относящегося '
    'к замечанию фрагмента нет, верни пустой список source_ids. '
    'Для answer список issues пуст. Для search укажи непустой уточнённый запрос '
    'строкой и замечания. Во всех остальных случаях query равен null.'
)


class VerificationAgent:
    def __init__(self, model: StructuredVerifier) -> None:
        self.model = model

    def check_context(self, question: str, hits: Sequence[Hit]) -> VerificationResult:
        question = question.strip()
        if not question:
            raise ValueError('Введите исходный вопрос.')
        if not hits:
            return VerificationResult(
                'search', (VerificationIssue(question, 'Поиск не нашёл фрагментов.', ()),),
                question,
            )
        return self._check(
            'Проверь, хватает ли фрагментов для всех частей исходного вопроса. '
            'Выбери answer, если можно ответить полностью, иначе search. '
            'В запросе для поиска уточни именно недостающую часть.',
            question, [self._source(hit) for hit in hits], {'answer', 'search'},
        )

    def check_draft(self, question: str, draft: AnswerDraft) -> VerificationResult:
        return self._check(
            'Проверь черновик по исходному вопросу и фрагментам. Проверь полноту, '
            'определения, формулы, фактические утверждения и каждую ссылку [N]. '
            'Номер [N] соответствует полю number. Укажи точное утверждение или '
            'пропущенную часть вопроса и фрагменты, к которым относится замечание. '
            'Выбери answer, если черновик можно показать, revise, если его можно '
            'исправить по имеющимся фрагментам, или search, если нужно найти недостающее.',
            question,
            [dict(self._source(hit), number=number) for number, hit in draft.sources.items()],
            {'answer', 'search', 'revise'}, draft=draft.text,
        )

    @staticmethod
    def _source(hit: Hit) -> dict:
        chunk = hit.chunk
        return {'id': chunk.id, 'document': chunk.document, 'page': chunk.page,
                'text': chunk.text}

    def _check(self, instruction, question, sources, allowed, **extra) -> VerificationResult:
        result = self.model.structured(
            instruction + _RESULT_FORMAT, dict(question=question, sources=sources, **extra),
        )
        if not isinstance(result, dict):
            raise ValueError('Ожидался JSON-объект с результатом проверки.')
        decision, issues, query = (result.get(key) for key in ('decision', 'issues', 'query'))
        if not isinstance(decision, str) or decision not in allowed:
            raise ValueError('Недопустимое решение проверки.')
        if not isinstance(issues, list) or bool(issues) != (decision != 'answer'):
            raise ValueError('Список замечаний не соответствует решению проверки.')
        if decision == 'search':
            if not isinstance(query, str) or not query.strip():
                raise ValueError('Для повторного поиска нужен уточнённый запрос.')
            query = query.strip()
        elif query is not None:
            raise ValueError('Поисковый запрос допустим только для решения search.')

        source_ids = {source['id'] for source in sources}
        remarks = []
        for issue in issues:
            if not isinstance(issue, dict):
                raise ValueError('Ожидался объект замечания.')
            claim, comment, ids = (issue.get(key) for key in ('claim', 'comment', 'source_ids'))
            if any(not isinstance(value, str) or not value.strip() for value in (claim, comment)):
                raise ValueError('У замечания должны быть утверждение и пояснение.')
            if not isinstance(ids, list) or any(
                not isinstance(source_id, str) or source_id not in source_ids for source_id in ids
            ):
                raise ValueError('В замечании указан неизвестный источник.')
            remarks.append(VerificationIssue(claim.strip(), comment.strip(), tuple(ids)))
        return VerificationResult(decision, tuple(remarks), query)
