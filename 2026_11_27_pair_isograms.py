"""Words in which every letter that appears, appears exactly k times (k=2, 3).
Unasked thing for 2026-11-27. Reads /usr/share/dict/words, lowercase entries only."""
from collections import Counter
words = [w.strip() for w in open("/usr/share/dict/words") if w.strip().islower() and w.strip().isalpha()]
for k in (2, 3):
    hits = [w for w in words if set(Counter(w).values()) == {k}]
    hits.sort(key=len, reverse=True)
    print(f"k={k}: {len(hits)} words; longest: {hits[:12]}")
