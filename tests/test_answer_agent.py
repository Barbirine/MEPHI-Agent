import json
import time

import httpx
import pytest

from rag.answer_agent import AnswerAgent
from rag.gigachat_client import GigaChatClient, GigaChatError
from rag.llm import REFUSAL
from rag.models import Chunk, Hit


MATRIX = Hit(Chunk(
    'matrix-definition', 'algebra.pdf', 4,
    'Матрица — прямоугольная таблица элементов, расположенных в строках и столбцах.',
), 0.88)
VECTOR = Hit(Chunk(
    'vector-definition', 'algebra.pdf', 6,
    'Вектор в координатной записи — упорядоченный набор координат.',
), 0.79)
TRANSPOSE = Hit(Chunk(
    'matrix-transpose', 'algebra.pdf', 7,
    'При транспонировании матрицы её строки становятся столбцами.',
), 0.81)


class StubClient:
    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    def post(self, endpoint, payload):
        self.requests.append((endpoint, payload))
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': self.reply}}]}


def test_gigachat_2_request_for_matrix_definition():
    question = 'Что такое матрица?'
    reply = 'Матрица — прямоугольная таблица элементов [1].'

    def respond(request):
        if request.url.path.endswith('/oauth'):
            return httpx.Response(200, json={
                'access_token': 'test-token', 'expires_at': int((time.time() + 1800) * 1000),
            })
        assert request.url.path == '/v1/chat/completions'
        assert request.headers['Authorization'] == 'Bearer test-token'
        body = json.loads(request.content)
        assert body['model'] == 'GigaChat-2'
        system, user = body['messages']
        assert system['role'] == 'system'
        assert 'начни с самого определения' in system['content']
        assert 'раскрой обе части сравнения' in system['content']
        assert 'После каждого фактического утверждения поставь [N]' in system['content']
        assert user['role'] == 'user'
        assert json.loads(user['content']) == {
            'question': question,
            'sources': [{'source': 1, 'document': 'algebra.pdf', 'page': 4, 'text': MATRIX.chunk.text}],
        }
        return httpx.Response(200, json={
            'choices': [{'finish_reason': 'stop', 'message': {'content': reply}}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        result = AnswerAgent(GigaChatClient('test-key', http_client=http)).draft(question, [MATRIX])

    assert result.text == reply
    assert result.citation_ids == [1]
    assert result.sources == {1: MATRIX}
    assert result.source_numbers == {MATRIX.chunk.id: 1}
    assert not result.insufficient_information


def test_source_numbers_survive_reordering_and_repeated_fragments():
    client = StubClient('Матрица — таблица [1]. Вектор — набор координат [2].')
    agent = AnswerAgent(client)
    first = agent.draft('Сравни матрицу и вектор', [MATRIX, VECTOR])
    client.reply = 'Транспонирование меняет строки и столбцы местами [3]. Это операция над матрицей [1][3].'
    second = agent.draft('Что такое транспонирование матрицы?', [TRANSPOSE, MATRIX, MATRIX],
                         source_numbers=first.source_numbers)

    assert first.source_numbers == {MATRIX.chunk.id: 1, VECTOR.chunk.id: 2}
    assert second.source_numbers == {MATRIX.chunk.id: 1, VECTOR.chunk.id: 2, TRANSPOSE.chunk.id: 3}
    assert second.citation_ids == [1, 3]
    assert list(second.sources.items()) == [(3, TRANSPOSE), (1, MATRIX)]
    sent_sources = json.loads(client.requests[-1][1]['messages'][1]['content'])['sources']
    assert [source['source'] for source in sent_sources] == [3, 1]


@pytest.mark.parametrize('bad_marker', ['[0]', '[2]', '[-1]', '[01]', '[ 1 ]', '[1, 2]'])
def test_rejects_bad_citation_even_when_another_is_valid(bad_marker):
    agent = AnswerAgent(StubClient(f'Матрица — таблица [1]. Ещё один факт {bad_marker}.'))
    with pytest.raises(ValueError, match='неверном формате или на отсутствующий фрагмент'):
        agent.draft('Что такое матрица?', [MATRIX], source_numbers={MATRIX.chunk.id: 1, VECTOR.chunk.id: 2})


def test_refusal_with_and_without_context():
    client = StubClient(f'\n{REFUSAL}\n')
    agent = AnswerAgent(client)
    without_context = agent.draft('Что такое матрица?', [])
    assert without_context.text == REFUSAL
    assert without_context.insufficient_information
    assert without_context.sources == {}
    assert not client.requests

    with_context = agent.draft('Что такое матрица?', [VECTOR])
    assert with_context.text == REFUSAL
    assert with_context.insufficient_information
    assert with_context.citation_ids == []
    assert with_context.sources == {1: VECTOR}
    assert len(client.requests) == 1


def test_rejects_draft_without_sources():
    agent = AnswerAgent(StubClient('Матрица — прямоугольная таблица.'))
    with pytest.raises(ValueError, match='без ссылок'):
        agent.draft('Что такое матрица?', [MATRIX])


def test_rejects_conflicting_identifiers_before_generation():
    client = StubClient('Матрица — таблица [1].')
    agent = AnswerAgent(client)
    conflicting_hit = Hit(Chunk(MATRIX.chunk.id, 'other.pdf', 12, 'Другой фрагмент.'), 0.7)
    with pytest.raises(ValueError, match='одинаковый идентификатор'):
        agent.draft('Что такое матрица?', [MATRIX, conflicting_hit])
    with pytest.raises(ValueError, match='разные номера'):
        agent.draft('Что такое матрица?', [MATRIX, VECTOR],
                    source_numbers={MATRIX.chunk.id: 1, VECTOR.chunk.id: 1})
    assert not client.requests


def test_model_timeout_propagates_as_error():
    def respond(request):
        if request.url.path.endswith('/oauth'):
            return httpx.Response(200, json={
                'access_token': 'test-token', 'expires_at': int((time.time() + 1800) * 1000),
            })
        raise httpx.ReadTimeout('test timeout', request=request)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        agent = AnswerAgent(GigaChatClient('test-key', http_client=http))
        with pytest.raises(GigaChatError, match='не ответил вовремя'):
            agent.draft('Что такое матрица?', [MATRIX])
