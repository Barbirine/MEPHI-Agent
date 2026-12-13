from unittest.mock import Mock

import pytest

from rag.answer_agent import AnswerDraft
from rag.models import Chunk, Hit
from rag.verification_agent import GigaChatVerifier, VerificationAgent


def test_context_requests_search_for_missing_triangle_method():
    model = Mock()
    model.structured.return_value = {
        'decision': 'search', 'query': 'правило треугольника сложение векторов',
        'issues': [{'claim': 'Построение методом треугольника',
                    'comment': 'Найдено только правило параллелограмма.', 'source_ids': ['v1']}],
    }
    hit = Hit(Chunk('v1', 'vectors.pdf', 2, 'Правило параллелограмма'), 0.8)
    result = VerificationAgent(model).check_context('Как сложить векторы методом треугольника?', [hit])
    assert result.decision == 'search'
    assert result.query == 'правило треугольника сложение векторов'
    assert result.issues[0].source_ids == ('v1',)


def test_draft_check_keeps_original_number_for_revision():
    client = Mock()
    client.post.return_value = {'choices': [{'finish_reason': 'stop', 'message': {'content':
        '{"decision":"revise","issues":[{"claim":"Определение матрицы",'
        '"comment":"Добавь определение из источника.","source_ids":["m1"]}],"query":null}'}}]}
    hit = Hit(Chunk('m1', 'algebra.pdf', 3, 'Матрица — прямоугольная таблица элементов.'), 0.9)
    draft = AnswerDraft('Матрицы бывают квадратными [7].', [7], {7: hit}, {'m1': 7})
    result = VerificationAgent(GigaChatVerifier(client)).check_draft('Что такое матрица?', draft)
    assert result.decision == 'revise'
    assert result.issues[0].source_ids == ('m1',)
    assert '"number": 7' in client.post.call_args.args[1]['messages'][1]['content']


def test_unknown_source_is_rejected():
    model = Mock()
    model.structured.return_value = {
        'decision': 'search', 'query': 'определение',
        'issues': [{'claim': 'Определение', 'comment': 'Пропущено', 'source_ids': ['invented']}],
    }
    hit = Hit(Chunk('m1', 'algebra.pdf', 3, 'Текст'), 0.9)
    with pytest.raises(ValueError, match='неизвестный источник'):
        VerificationAgent(model).check_context('Что такое матрица?', [hit])


def test_empty_search_does_not_call_model():
    model = Mock()
    result = VerificationAgent(model).check_context('Что такое матрица?', [])
    assert (result.decision, result.query) == ('search', 'Что такое матрица?')
    model.structured.assert_not_called()
