"""Flag unknown citations and citations to sources absent from the turn."""
from __future__ import annotations


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_bases = {doc_id.split("@", 1)[0] for doc_id in allowed_ids}
    ungrounded = []
    for citation in answer.citations:
        observed = citation in allowed_ids if "@" in citation else citation in allowed_bases
        if not observed or not corpus.exists(citation):
            ungrounded.append(citation)
    return answer, {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "action": "flagged" if ungrounded else "none",
    }
