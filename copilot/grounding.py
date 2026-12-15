"""Strict structured provider-output parsing and deterministic evidence checks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


NUMBER_RE = re.compile(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?!\w)")


@dataclass(frozen=True)
class GroundedClaim:
    kind: str
    key: str
    value: int | float | None
    evidence: str
    text: str
    source_ref: str


@dataclass(frozen=True)
class StructuredProviderResponse:
    answer: str
    claims: tuple[GroundedClaim, ...]
    source_refs: tuple[str, ...]


def parse_provider_response(raw: object) -> StructuredProviderResponse:
    """Parse the exact JSON contract; malformed or extra fields fail closed."""
    import json

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            raise ValueError("Provider response was not valid JSON.") from None
    if not isinstance(raw, dict) or set(raw) != {"answer", "claims", "source_refs"}:
        raise ValueError("Provider response did not match the required schema.")
    answer, claims, refs = raw["answer"], raw["claims"], raw["source_refs"]
    if (
        not isinstance(answer, str) or len(answer) > 4000
        or not isinstance(claims, list) or len(claims) > 8
        or not isinstance(refs, list) or len(refs) > 8
    ):
        raise ValueError("Provider response fields had invalid types.")
    parsed_claims: list[GroundedClaim] = []
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"kind", "key", "value", "evidence", "text", "source_ref"}:
            raise ValueError("Provider claim did not match the required schema.")
        kind, key, value = claim["kind"], claim["key"], claim["value"]
        evidence, text, source_ref = claim["evidence"], claim["text"], claim["source_ref"]
        if (
            not isinstance(kind, str) or kind not in {"metric", "document"}
            or not isinstance(key, str)
            or (value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))))
            or not all(isinstance(item, str) for item in (evidence, text, source_ref))
        ):
            raise ValueError("Provider claim values had invalid types.")
        parsed_claims.append(GroundedClaim(kind, key, value, evidence, text, source_ref))
    if not all(isinstance(ref, str) for ref in refs):
        raise ValueError("Provider source references had invalid types.")
    return StructuredProviderResponse(answer, tuple(parsed_claims), tuple(refs))


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return Decimal(str(value)).normalize()
    except InvalidOperation:
        return None


def _numeric_claims(text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for match in NUMBER_RE.findall(text):
        normalized = match.rstrip("%")
        try:
            values.add(Decimal(normalized.replace(",", "")).normalize())
        except InvalidOperation:
            continue
    return values


def _lookup(context: dict[str, Any], path: str) -> object:
    value: object = context
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def validate_metric_response(
    response: StructuredProviderResponse,
    approved_context: dict[str, Any],
) -> bool:
    """Accept provider metrics only when claim keys and values match app data.

    The UI still renders the canonical local answer. Provider prose is never used
    as a factual response, avoiding unsupported non-numeric paraphrases.
    """
    if not response.answer.strip() or not response.claims:
        return False
    expected_refs: set[str] = set()
    claimed_numbers: set[Decimal] = set()
    for claim in response.claims:
        if claim.kind != "metric" or claim.key.startswith("/") or ".." in claim.key:
            return False
        actual = _lookup(approved_context, claim.key)
        claim_value = _decimal(claim.value)
        actual_value = _decimal(actual)
        if claim_value is None or actual_value is None or claim_value != actual_value:
            return False
        if claim.evidence != f"{claim.key}={claim.value}":
            return False
        if claim.source_ref != "active application summary":
            return False
        expected_refs.add(claim.source_ref)
        claimed_numbers.add(claim_value)
    if set(response.source_refs) != expected_refs or len(response.source_refs) != len(expected_refs):
        return False
    # Every number emitted by provider prose must be a number it claimed and verified.
    return _numeric_claims(response.answer).issubset(claimed_numbers)


def validate_document_response(
    response: StructuredProviderResponse,
    retrieved: list[object],
) -> bool:
    """Require exact source quotations and references from the retrieved set."""
    if not response.answer.strip() or not response.claims:
        return False
    chunks: dict[str, list[str]] = {}
    for chunk in retrieved:
        reference = str(getattr(chunk, "source_ref", ""))
        chunks.setdefault(reference, []).append(str(getattr(chunk, "text", "")))
    expected_refs: set[str] = set()
    statements: list[str] = []
    for claim in response.claims:
        if claim.kind != "document" or claim.value is not None or claim.source_ref not in chunks:
            return False
        if not claim.evidence.strip() or claim.text != claim.evidence:
            return False
        if not any(claim.evidence in chunk_text for chunk_text in chunks[claim.source_ref]):
            return False
        if len(claim.text) > 800 or "\n" in claim.text:
            return False
        expected_refs.add(claim.source_ref)
        statements.append(claim.text)
    if set(response.source_refs) != expected_refs or len(response.source_refs) != len(expected_refs):
        return False
    # Do not accept extra ungrounded prose around the quoted evidence.
    return response.answer == "\n".join(statements)
