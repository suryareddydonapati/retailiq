"""Read-only retrieval and extractive answers over approved RetailIQ guidance."""

from __future__ import annotations

from dataclasses import dataclass

from .grounding import StructuredProviderResponse, parse_provider_response, validate_document_response
from .knowledge import INJECTION_TEXT, KnowledgeChunk, KnowledgeIndex
from .providers import LLMProvider, ProviderUnavailable, configured_provider
from .service import SECRET_OR_PATH


@dataclass(frozen=True)
class KnowledgeAnswer:
    text: str
    status: str
    source_refs: tuple[str, ...] = ()
    provider_error: bool = False


def answer_from_knowledge(
    question: str,
    index: KnowledgeIndex,
    *,
    provider: LLMProvider | None = None,
    allow_external_context: bool = False,
) -> KnowledgeAnswer:
    """Retrieve evidence and return only exact, cited source sentences."""
    prompt = question.strip()
    if not prompt or len(prompt) > 1000 or INJECTION_TEXT.search(prompt) or SECRET_OR_PATH.search(prompt):
        return KnowledgeAnswer("I can only search approved RetailIQ guidance. Remove private details or rephrase the question.", "unavailable")
    chunks = index.retrieve(prompt)
    if not chunks:
        return KnowledgeAnswer(
            "I couldn't find a relevant answer in the approved RetailIQ guidance. Try asking about uploads, metrics, forecasting, model evaluation, or privacy.",
            "unavailable",
        )
    # Offline-first answer is an exact evidence sentence from the highest-ranked chunk.
    top = index.best_sentence(prompt, chunks) or chunks[0]
    local_text = top.text
    refs = (top.source_ref,)
    active_provider = provider
    if active_provider is None and allow_external_context:
        active_provider = configured_provider()
    if active_provider is not None and allow_external_context:
        evidence = [
            {"source_ref": chunk.source_ref, "text": chunk.text}
            for chunk in chunks
        ]
        try:
            response = active_provider.generate(prompt, {"knowledge_evidence": evidence})
            if not isinstance(response, StructuredProviderResponse):
                response = parse_provider_response(response)
            if validate_document_response(response, chunks):
                return KnowledgeAnswer(response.answer, "documentation", response.source_refs)
            return KnowledgeAnswer(local_text, "documentation", refs, True)
        except (ProviderUnavailable, ValueError, TypeError):
            return KnowledgeAnswer(local_text, "documentation", refs, True)
        except Exception:
            return KnowledgeAnswer(local_text, "documentation", refs, True)
    return KnowledgeAnswer(local_text, "documentation", refs)


def should_use_knowledge(question: str, local_data_answer: str) -> bool:
    """Route procedural/definition questions away from live metric answering."""
    import re

    text = question.casefold()
    if local_data_answer.startswith("That breakdown is not available"):
        return False
    if "remove credentials" in local_data_answer.casefold():
        return False
    # Explicit live/current phrasing wins over documentation concepts.
    if re.search(r"\b(active|current|selected|holdout|my model|this dataset|this model)\b", text):
        return False
    documentation_question = re.search(
        r"\b(define|what does .+ mean|what is .+ meaning|how do i|how can i|how to|"
        r"explain|how does (?:forecast|training|ml studio) .+ work|which file formats|what formats|"
        r"where can i learn|where (?:does|do|is|are) .*upload|"
        r"workflow steps|guided workflow|which models can|what models can|demo datasets? .*real|"
        r"synthetic data|privacy|login|tenant identity|customer rows|"
        r"what is (?:the )?(?:mae|rmse|mean absolute error|root mean squared error)\b|"
        r"what does (?:mae|rmse) measure)\b", text,
    )
    if documentation_question:
        return True
    return local_data_answer.startswith("I can answer questions about")
