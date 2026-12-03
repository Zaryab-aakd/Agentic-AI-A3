"""A bounded, extractive rolling summary of facts supplied by the user."""
from __future__ import annotations

import re

from harness.common import approx_tokens

from .base import Memory, MemoryRead, fit_to_budget

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|[\r\n]+")
_QUESTION = re.compile(
    r"^(?:who|what|when|where|which|why|how|can|could|would|should|is|are|does|do|did|please)\b",
    re.IGNORECASE,
)
_REPLACEMENT = re.compile(
    r"^(?:correction[:,]?\s*|actually[,]?\s*)?(.+?)\s+not\s+(.+?)[.!]?$",
    re.IGNORECASE,
)
_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{4})\b",
    re.IGNORECASE,
)


class SummaryMemory(Memory):
    code = "M1"
    # An internal limit permits ablation without changing the fixed harness budget.
    storage_tokens = 768

    def __init__(self):
        self.summary: dict[str, str] = {}
        self.backend = None

    def reset(self, session_id):
        self.summary.pop(session_id, None)

    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        lines = self.summary.get(session_id, "").splitlines()
        text = fit_to_budget(lines, budget_tokens, count_tokens)
        # The actual concatenated token count can differ from the sum of each line.
        while text and count_tokens(text) > budget_tokens:
            text = text.partition("\n")[2]
        items = [{"fact": line} for line in text.splitlines()]
        return MemoryRead(text=text, items=items, retrieval_hint=text)

    def write(self, session_id, turn, user_msg, answer, state) -> list[dict]:
        lines = self.summary.get(session_id, "").splitlines()
        for sentence in _SENTENCE.split(user_msg.strip()):
            sentence = " ".join(sentence.split())
            if not sentence or sentence.endswith("?") or _QUESTION.match(sentence):
                continue

            # Apply an explicit correction only when the old value occurs once.
            correction = _REPLACEMENT.fullmatch(sentence)
            if correction:
                new, old = correction.groups()
                date = _DATE.search(new)
                if date and _DATE.fullmatch(old):
                    new = date.group()
                    pattern = re.compile(r"(?<!\w)" + re.escape(old) + r"(?!\w)", re.IGNORECASE)
                    if sum(len(pattern.findall(line)) for line in lines) == 1:
                        lines = [pattern.sub(lambda _: new, line) for line in lines]
                        continue

            # Repeated statements move to the most recent position.
            lines = [line for line in lines if line.casefold() != sentence.casefold()]
            lines.append(sentence)

        count = self.backend.count_tokens if self.backend is not None else approx_tokens
        # An individual oversized sentence must not flush the existing summary.
        lines = [line for line in lines if count(line) + 1 <= self.storage_tokens]
        self.summary[session_id] = fit_to_budget(lines, self.storage_tokens, count)
        while self.summary[session_id] and count(self.summary[session_id]) > self.storage_tokens:
            self.summary[session_id] = self.summary[session_id].partition("\n")[2]
        return [{"turn": turn, "summary": self.summary[session_id]}]
