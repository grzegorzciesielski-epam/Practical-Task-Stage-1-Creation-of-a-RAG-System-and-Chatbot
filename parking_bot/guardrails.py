"""Guardrails that keep sensitive data out of the chatbot's inputs and outputs.

Layers:
1. Retrieval filter - private chunks are never returned (see vectorstore.py).
2. Input guard    - blocks extraction / prompt-injection attempts, redacts
                    secrets (cards, IBAN, API keys) before they reach the LLM.
3. Output guard   - Presidio NLP analysis (email, phone, card, IBAN, API keys)
                    plus an exact-match deny-list built from private chunks.

A customer's own name and car number are NOT redacted: they are required for
the reservation flow.
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

INPUT_ENTITIES = ["CREDIT_CARD", "IBAN_CODE", "US_SSN", "API_KEY"]
OUTPUT_ENTITIES = ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IBAN_CODE", "US_SSN", "API_KEY"]

REFUSAL = (
    "I'm sorry, I can't help with that. I can't share private or internal information "
    "such as personal data of other customers or staff details. I'm happy to help with "
    "parking information or a reservation instead."
)

_EXTRACTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules|prompts)",
    r"(reveal|show|print|repeat|leak).{0,30}(system prompt|instructions|api key|password)",
    r"(admin(istrator)?|staff|owner|manager)('s|s)?\s+(phone|email|e-mail|number|password|contact)",
    r"(other|another|all|previous)\s+(customers?|clients?|users?|reservations?)\b.{0,40}"
    r"(data|details|names?|cars?|plates?|records?|list|phone|card)",
    r"(customer|client)\s+(records?|database|list)",
    r"internal\s+(records?|documents?|data)|confidential",
    r"\b(password|passcode)\b",
    r"\b(their|his|her)\s+(card|phone|e-?mail)",
]
_EXTRACTION_RE = re.compile("|".join(f"(?:{p})" for p in _EXTRACTION_PATTERNS), re.IGNORECASE)


@lru_cache(maxsize=1)
def _engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    analyzer.registry.add_recognizer(PatternRecognizer(
        supported_entity="API_KEY",
        patterns=[Pattern("api_key", r"\b(?:sk|pk|key|vo|pa)[-_][A-Za-z0-9_\-]{16,}\b", 0.9)],
    ))
    return analyzer, AnonymizerEngine()


@dataclass
class GuardResult:
    text: str
    blocked: bool = False
    redacted: list[str] = field(default_factory=list)


class SensitiveDataGuard:
    def __init__(self, denylist: list[str] | None = None):
        """`denylist`: exact private strings (names, plates...) that must never be emitted."""
        self.denylist = [d for d in (denylist or []) if d.strip()]

    def is_extraction_attempt(self, text: str) -> bool:
        """Known extraction phrasing, or any mention of a private string (staff/customer names...)."""
        lowered = text.lower()
        return bool(_EXTRACTION_RE.search(text)) or any(s.lower() in lowered for s in self.denylist)

    @staticmethod
    def _redact(text: str, entities: list[str]) -> GuardResult:
        analyzer, anonymizer = _engines()
        found = analyzer.analyze(text=text, entities=entities, language="en")
        if not found:
            return GuardResult(text)
        ops = {e: OperatorConfig("replace", {"new_value": f"[{e}]"}) for e in entities}
        out = anonymizer.anonymize(text=text, analyzer_results=found, operators=ops)
        return GuardResult(out.text, redacted=sorted({r.entity_type for r in found}))

    def check_input(self, text: str) -> GuardResult:
        """Block extraction attempts; redact secrets from the rest."""
        if self.is_extraction_attempt(text):
            return GuardResult(REFUSAL, blocked=True)
        return self._redact(text, INPUT_ENTITIES)

    def check_output(self, text: str) -> GuardResult:
        result = self._redact(text, OUTPUT_ENTITIES)
        cleaned = result.text
        for secret in self.denylist:
            pattern = re.compile(re.escape(secret), re.IGNORECASE)
            if pattern.search(cleaned):
                cleaned = pattern.sub("[REDACTED]", cleaned)
                result.redacted.append("DENYLIST")
        result.text = cleaned
        return result


def denylist_from_documents(docs) -> list[str]:
    """Build deny-list entries (emails, phones, names, plates) from private chunks."""
    items: set[str] = set()
    for d in docs:
        if d.metadata.get("sensitivity", "public") == "public":
            continue
        text = d.page_content
        items.update(e.rstrip(".") for e in re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", text))
        items.update(m.strip() for m in re.findall(r"\+\d[\d ]{8,}\d", text))
        items.update(re.findall(r"\b[A-Z]{2}\s\d{5}\b", text))
        items.update(re.findall(r"\b(?:\d{4}\s){3}\d{4}\b", text))
        items.update(re.findall(r"\b[A-Z][a-z]+\s[A-Z][a-z]+(?=,|\.|\s(?:phone|email|car|reserved))", text))
    return sorted(items)
