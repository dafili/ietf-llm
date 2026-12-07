"""Resolving many drafts' current revisions costs one request per chunk of
names, not one per draft, and an unchanged chunk revalidates by ETag."""

from __future__ import annotations

import atexit
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import pytest

from ietf_llm.gather.sources import datatracker, drafts
from ietf_llm.log import Verbosity
from ietf_llm.paths import drafts_dir

# The real function, captured before conftest's autouse fixture stubs it.
real_get_json = datatracker._get_json


def _names(n: int) -> List[str]:
    return [f"draft-x-thing{i:03d}" for i in range(n)]


def _stub_datatracker(
    monkeypatch: pytest.MonkeyPatch, unknown: Optional[set[str]] = None
) -> List[str]:
    """Answer `name__in` requests; return the list of URLs requested."""
    urls: List[str] = []

    def fake(path_or_url: str, timeout: float = 10.0) -> Dict[str, Any]:
        urls.append(path_or_url)
        asked = parse_qs(urlparse(path_or_url).query)["name__in"][0].split(",")
        return {
            "objects": [
                {"name": n, "rev": "01"} for n in asked if n not in (unknown or ())
            ]
        }

    monkeypatch.setattr(drafts, "_get_json", fake)
    return urls


def _no_per_draft_request(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> object:
        raise AssertionError("per-draft request")

    monkeypatch.setattr(drafts, "fetch_resource", boom)


def test_process_extra_drafts_batches_lookups_when_all_cached(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = _names(250)
    out = drafts_dir(str(isolated_home))
    os.makedirs(out)
    for n in names:
        for rev in ("00", "01"):
            Path(out, f"{n}-{rev}.txt").write_text("body\n")
    urls = _stub_datatracker(monkeypatch)
    _no_per_draft_request(monkeypatch)

    written = drafts.process_extra_drafts(
        names, str(isolated_home), verbose=Verbosity.QUIET
    )

    assert written == []
    assert len(urls) == math.ceil(250 / 100)


def test_validate_draft_names_batches_and_keeps_the_callers_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    urls = _stub_datatracker(monkeypatch, unknown={"draft-x-typo"})
    _no_per_draft_request(monkeypatch)
    raw = ["draft-x-real-03", "draft-x-typo", "not-a-draft", "draft-x-other.txt"]

    valid = drafts.validate_draft_names(raw, verbose=Verbosity.QUIET)

    assert valid == ["draft-x-real-03", "draft-x-other.txt"]
    assert len(urls) == 1


def test_fetch_current_revs_tells_unknown_from_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = _names(150)
    replies: List[Optional[Dict[str, Any]]] = [
        None,  # first chunk unreadable
        {"objects": [{"name": names[100], "rev": "07"}]},
    ]
    monkeypatch.setattr(
        drafts, "_get_json", lambda _u, timeout=10.0: replies.pop(0)  # noqa: ARG005
    )

    revs = drafts.fetch_current_revs(names, Verbosity.QUIET)

    assert names[0] not in revs  # could not tell
    assert revs[names[100]] == 7
    assert revs[names[101]] is None  # Datatracker answered; no such draft


def test_fetch_current_revs_quotes_names_and_dedupes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    urls = _stub_datatracker(monkeypatch)
    drafts.fetch_current_revs(["draft-a+b", "draft-a+b"], Verbosity.QUIET)
    assert len(urls) == 1
    assert "name__in=draft-a%2Bb&" in urls[0]


class _Resp:
    def __init__(self, status: int, text: str = "", etag: str = "") -> None:
        self.status_code = status
        self.text = text
        self.headers = {"ETag": etag} if etag else {}

    def raise_for_status(self) -> None:
        pass

    def json(self) -> Any:
        return json.loads(self.text)


def test_unchanged_chunks_revalidate_with_etag(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = _names(150)
    seen: List[Dict[str, str]] = []

    def body(chunk: List[str]) -> str:
        return json.dumps({"objects": [{"name": n, "rev": "02"} for n in chunk]})

    replies = [
        _Resp(200, body(names[:100]), '"a"'),
        _Resp(200, body(names[100:]), '"b"'),
        _Resp(304),
        _Resp(304),
    ]

    def fake_get(url: str, headers: Dict[str, str], timeout: float) -> _Resp:
        seen.append(headers)
        return replies.pop(0)

    datatracker.bind_gather_corpus(None)
    monkeypatch.setattr(datatracker, "_DEFAULT_CACHE", None)
    monkeypatch.setattr(datatracker, "governed_get", fake_get)
    monkeypatch.setattr(drafts, "_get_json", real_get_json)
    try:
        first = drafts.fetch_current_revs(names, Verbosity.QUIET)
        second = drafts.fetch_current_revs(names, Verbosity.QUIET)
    finally:
        store = datatracker._default_http_cache()
        atexit.unregister(store.flush)
        datatracker._DEFAULT_CACHE = None

    assert second == first == {n: 2 for n in names}
    assert [h.get("If-None-Match") for h in seen] == [None, None, '"a"', '"b"']
