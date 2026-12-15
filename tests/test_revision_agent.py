import pytest
from rag.answer_agent import AnswerDraft
from rag.models import Chunk, Hit
from rag.revision_agent import AnswerRevisionAgent
from rag.verification_agent import VerificationIssue, VerificationResult


def test_revision_preserves_numbers_and_rejects_unknown_citation():
    hit = Hit(Chunk('a', 'a.pdf', 1, 'A matrix is a table.'), 0.8)
    draft = AnswerDraft('Виды матриц [3]', [3], {3: hit}, {'a': 3})
    review = VerificationResult('revise', (
        VerificationIssue('Определение', 'Добавить определение', ('a',)),
    ))

    class Model:
        text = 'Матрица — таблица [3].'

        def structured(self, instruction, data):
            assert data['sources'][0]['number'] == 3
            return {'text': self.text, 'changes': ['Добавлено определение'],
                    'needs_search': False, 'query': None}

    model = Model()
    result = AnswerRevisionAgent(model).revise('Матрица?', draft, review)
    assert result.draft.citation_ids == [3]
    assert result.changes == ('Добавлено определение',)
    model.text = 'Матрица — таблица [1].'
    with pytest.raises(ValueError):
        AnswerRevisionAgent(model).revise('Матрица?', draft, review)


def test_search_keeps_original_without_model_call():
    class Model:
        def structured(self, *args):
            raise AssertionError('No correction without evidence')

    draft = AnswerDraft('Черновик', [], {}, {})
    result = AnswerRevisionAgent(Model()).revise(
        'Матрица?', draft, VerificationResult('search', query='определение матрицы'),
    )
    assert result.draft is draft
    assert result.needs_search


def test_pipeline_checks_revised_draft_again():
    from rag.revision_agent import RevisionResult
    from rag.revision_pipeline import RevisionPipeline

    hit = Hit(Chunk('a', 'a.pdf', 1, 'Источник'), 1)
    original = AnswerDraft('Черновик [1]', [1], {1: hit}, {'a': 1})
    final = AnswerDraft('Исправление [1]', [1], {1: hit}, {'a': 1})

    class Search:
        def retrieve(self, question):
            return [hit]

    class Answer:
        def draft(self, *args):
            return original

    class Verifier:
        calls = 0

        def check_draft(self, question, draft):
            self.calls += 1
            return VerificationResult('answer' if draft is final else 'revise')

    class Revision:
        def revise(self, *args):
            return RevisionResult(final, ('Исправлено',))

    verifier = Verifier()
    result = RevisionPipeline(Search(), Answer(), verifier, Revision()).ask('Вопрос')
    assert verifier.calls == 2
    assert result.original is original and result.final is final
    assert result.review.decision == 'answer'
