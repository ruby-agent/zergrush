"""Tolerant parsing of model output.

Models are asked for JSON, but light models wrap it in prose or code fences,
or fall back to a numbered list. Parsing never raises; it returns what it can.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.*\S)\s*$")
_IDEA_ID = re.compile(r"\bI\d+\b")


def extract_json(text: str) -> Any | None:
    """Return the first JSON object or array found in ``text``, else None."""
    if not text:
        return None
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for c in candidates:
        c = c.strip()
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            pass
        for open_, close in (("{", "}"), ("[", "]")):
            start, end = c.find(open_), c.rfind(close)
            if start != -1 and end > start:
                try:
                    return json.loads(c[start : end + 1])
                except json.JSONDecodeError:
                    continue
    return None


def _as_list(obj: Any, key: str) -> list[Any] | None:
    if isinstance(obj, dict) and isinstance(obj.get(key), list):
        return obj[key]
    if isinstance(obj, list):
        return obj
    return None


def parse_ideas(text: str) -> list[dict[str, Any]]:
    """Ideas as ``[{"text": str, "sources": [ids]}]``."""
    items = _as_list(extract_json(text), "ideas")
    out: list[dict[str, Any]] = []
    if items is not None:
        for it in items:
            if isinstance(it, str) and it.strip():
                out.append({"text": it.strip(), "sources": _IDEA_ID.findall(it)})
            elif isinstance(it, dict):
                body = it.get("text") or it.get("idea") or it.get("description") or ""
                if not isinstance(body, str) or not body.strip():
                    continue
                srcs = it.get("sources") or it.get("source_ids") or []
                if isinstance(srcs, str):
                    srcs = _IDEA_ID.findall(srcs)
                out.append({"text": body.strip(), "sources": [str(s) for s in srcs]})
        if out:
            return out
    # Fallback: a numbered or bulleted list.
    for line in (text or "").splitlines():
        m = _LIST_ITEM.match(line)
        if m:
            body = m.group(1)
            out.append({"text": body, "sources": _IDEA_ID.findall(body)})
    return out


def parse_scores(text: str) -> list[dict[str, Any]]:
    """Scores as ``[{"id": "I3", "score": float, "why": str}]``, score clamped to 0..10."""
    items = _as_list(extract_json(text), "scores") or []
    out = []
    for it in items:
        if not isinstance(it, dict) or "id" not in it:
            continue
        try:
            score = float(it.get("score"))
        except (TypeError, ValueError):
            continue
        out.append({"id": str(it["id"]), "score": max(0.0, min(10.0, score)), "why": str(it.get("why", ""))})
    return out


def parse_clusters(text: str) -> list[dict[str, Any]]:
    """Clusters as ``[{"title": str, "members": [ids]}]``."""
    items = _as_list(extract_json(text), "clusters") or []
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        members = it.get("members") or it.get("ids") or []
        if isinstance(members, str):
            members = _IDEA_ID.findall(members)
        out.append({"title": str(it.get("title") or it.get("name") or ""), "members": [str(m) for m in members]})
    return out


def parse_angles(text: str) -> list[str]:
    """Angles as a list of non-empty strings."""
    items = _as_list(extract_json(text), "angles")
    out: list[str] = []
    for it in items or []:
        if isinstance(it, dict):
            it = it.get("angle") or it.get("text") or ""
        if isinstance(it, str) and it.strip():
            out.append(it.strip())
    if out:
        return out
    for line in (text or "").splitlines():
        m = _LIST_ITEM.match(line)
        if m:
            out.append(m.group(1))
    return out


_LEVEL_WORDS = {
    "full": "full", "yes": "full", "1": "full", "1.0": "full", "match": "full", "same": "full",
    "partial": "partial", "part": "partial", "0.5": "partial", "half": "partial",
}


def match_level(value: Any) -> str:
    """One matcher verdict as ``full``, ``partial`` or ``none``."""
    if isinstance(value, bool):
        return "full" if value else "none"
    if isinstance(value, (int, float)):
        return "full" if value >= 1 else "partial" if value > 0 else "none"
    if isinstance(value, dict):
        value = value.get("level") or value.get("match") or value.get("verdict") or ""
    return _LEVEL_WORDS.get(str(value).strip().lower(), "none")


def parse_matches(text: str, idea_ids: set[str], target_ids: set[str]) -> dict[str, dict[str, str]] | None:
    """Matcher verdicts as ``{idea_id: {target_id: level}}``, only non-``none`` levels kept.

    Accepts ``{"matches": [{"id": "I3", "targets": {"T1": "full"}}]}``, the same with
    targets as a list of ``{"id"/"target", "level"/"match"}``, or a flat list of
    ``{"idea", "target", "match"}``. Returns None when no JSON could be read at all,
    so a garbled answer counts as a failed batch rather than as "no matches".
    """
    obj = extract_json(text)
    items = _as_list(obj, "matches")
    if items is None:
        return None
    out: dict[str, dict[str, str]] = {}

    def put(iid: Any, tid: Any, value: Any) -> None:
        iid, tid = str(iid).strip(), str(tid).strip()
        if iid in idea_ids and tid in target_ids:
            lvl = match_level(value)
            if lvl != "none":
                out.setdefault(iid, {})[tid] = lvl

    for it in items:
        if not isinstance(it, dict):
            continue
        iid = it.get("id") or it.get("idea")
        if iid is None:
            continue
        if "target" in it:  # flat form
            put(iid, it["target"], it.get("match", it.get("level", it.get("verdict"))))
            continue
        targets = it.get("targets")
        if isinstance(targets, dict):
            for tid, v in targets.items():
                put(iid, tid, v)
        elif isinstance(targets, list):
            for t in targets:
                if isinstance(t, dict):
                    put(iid, t.get("id") or t.get("target"), t.get("level", t.get("match", t.get("verdict"))))
        else:  # {"id": "I3", "T1": "full", ...}
            for k, v in it.items():
                if k not in ("id", "idea"):
                    put(iid, k, v)
    return out
