"""A bounded draft, review, revision and final verification workflow."""
from dataclasses import dataclass

from rag.answer_agent import AnswerAgent, AnswerDraft
from rag.revision_agent import AnswerRevisionAgent
from rag.verification_agent import VerificationAgent, VerificationResult


@dataclass(frozen=True)
class ReviewedAnswer:
    original: AnswerDraft
    final: AnswerDraft
    changes: tuple[str, ...]
    review: VerificationResult


class RevisionPipeline:
    def __init__(self, retriever, answer: AnswerAgent,
                 verifier: VerificationAgent, revision: AnswerRevisionAgent):
        self.retriever = retriever
        self.answer = answer
        self.verifier = verifier
        self.revision = revision

    def ask(self, question: str) -> ReviewedAnswer:
        hits = self.retriever.retrieve(question)
        original = self.answer.draft(question, hits)
        review = self.verifier.check_draft(question, original)
        result = self.revision.revise(question, original, review)
        if result.needs_search:
            # Keep the draft and request visible; never silently present it as verified.
            return ReviewedAnswer(original, original, (), VerificationResult(
                'search', review.issues, result.query,
            ))
        if result.draft == original:
            return ReviewedAnswer(original, original, (), review)
        final_review = self.verifier.check_draft(question, result.draft)
        return ReviewedAnswer(original, result.draft, result.changes, final_review)
