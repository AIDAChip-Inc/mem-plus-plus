"""The keyword lane's salient terms.

A term is a ``[a-z0-9]{3,}`` word of the lower-cased text, not a stop word and
not all digits. Its score is tf x idf: tf counts it in the last 3,000 chars of
the conversation, plus 3 per occurrence in the request; idf is
``log((n + 1) / (df + 1))`` over a corpus of the tenant's rows (counts only),
and a term in half of them or more is dropped. Corpus statistics are kept per
tenant rather than per project: a single project's rows are often too few to
tell common words from rare ones. The top ``m`` by score are kept, a tie going
to the term seen first (conversation, then request), so the same inputs always
give the same terms.

Document frequencies are cached per key in process (``CorpusStatsCache``):
loaded on a key's first keyword search, reloaded on the first search after
``ttl_seconds`` (10 minutes), least recently used keys evicted past
``max_entries``. An empty corpus is never cached. idf only ranks terms, so a
table up to 10 minutes stale picks at worst a slightly different term set; a
memory written meanwhile is still searchable, because the search itself reads
the live index.
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field

#: The tf span of the conversation.
CONVERSATION_CHARS = 3000
#: Each request occurrence counts this many times.
REQUEST_WEIGHT = 3
#: A term in this share of the corpus or more carries no signal.
MAX_DF_SHARE = 0.5

_WORD = re.compile(r"[a-z0-9]{3,}")

STOP = frozenset("""the and for that this with you are was were have has had not but can will would should could from they
them their there what when where which who why how all any into out our your its it's about just like also then than more
most some such only very let lets me my we us use using used please now need make sure yes okay ok one two get got want see
run file files done here thanks agent user been being does did doing each other over under again same new old way well
still back first last next time""".split())


def words(text: str) -> list[str]:
    """The candidate terms of ``text``, in order: never a stop word or all digits."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOP and not w.isdigit()]


@dataclass(frozen=True)
class CorpusStats:
    """``rows`` corpus rows; ``df[w]``: how many contain ``w``."""

    rows: int
    df: Mapping[str, int]

    @classmethod
    def of(cls, contents: Iterable[str]) -> CorpusStats:
        df: Counter[str] = Counter()
        rows = 0
        for content in contents:
            rows += 1
            df.update(set(words(content)))
        return cls(rows=rows, df=df)


def salient_terms(conversation: str, request: str, stats: CorpusStats, m: int) -> list[str]:
    tf: Counter[str] = Counter()
    for text, weight in ((conversation[-CONVERSATION_CHARS:], 1), (request, REQUEST_WEIGHT)):
        for w in words(text):
            tf[w] += weight
    n = stats.rows
    score = {
        w: c * math.log((n + 1) / (stats.df.get(w, 0) + 1))
        for w, c in tf.items()
        if stats.df.get(w, 0) < MAX_DF_SHARE * n
    }
    return sorted(score, key=lambda w: -score[w])[:m]


class CorpusStatsCache:
    """Per-key ``CorpusStats``; see the module docstring for refresh."""

    def __init__(self, *, ttl_seconds: float = 600.0, max_entries: int = 256,
                 clock: Callable[[], float] = time.monotonic):
        self._ttl = ttl_seconds
        self._max = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[Hashable, tuple[float, CorpusStats]] = OrderedDict()
        self._loading: dict[Hashable, _Loading] = {}

    def _fresh(self, key: Hashable) -> CorpusStats | None:
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None and self._clock() - hit[0] < self._ttl:
                self._entries.move_to_end(key)
                return hit[1]
            return None

    def get(self, key: Hashable, load: Callable[[], Iterable[str]]) -> CorpusStats:
        """The key's stats; on a miss one caller loads them and concurrent callers
        for the same key wait for that load instead of repeating it. A key's load
        lock lives only while a caller holds or waits for it, so failed or empty
        loads and evicted keys leave nothing behind."""
        if (stats := self._fresh(key)) is not None:
            return stats
        with self._lock:
            loading = self._loading.setdefault(key, _Loading())
            loading.users += 1
        try:
            with loading.lock:
                if (stats := self._fresh(key)) is not None:
                    return stats
                now = self._clock()
                stats = CorpusStats.of(load())
                if not stats.rows:
                    return stats  # never cache an empty corpus: its first memories must count at once
                with self._lock:
                    self._entries[key] = (now, stats)
                    self._entries.move_to_end(key)
                    while len(self._entries) > self._max:
                        self._entries.popitem(last=False)
                return stats
        finally:
            with self._lock:
                loading.users -= 1
                if not loading.users:
                    del self._loading[key]


@dataclass
class _Loading:
    """One key's load lock and how many callers hold or wait for it."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0
