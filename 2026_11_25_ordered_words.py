"""Words whose letters run in alphabetical order, forward or backward, from the system word list.

Run: python3 being/unasked/2026_11_25_ordered_words.py [/usr/share/dict/words]
"""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/usr/share/dict/words"
words = {w.strip().lower() for w in open(path, encoding="utf-8") if w.strip().isalpha()}

def run(w, sign):
    return all((b > a) if sign > 0 else (b < a) for a, b in zip(w, w[1:]))

for name, sign in (("strictly rising", 1), ("strictly falling", -1)):
    hits = sorted((w for w in words if run(w, sign)), key=lambda w: (-len(w), w))
    top = len(hits[0])
    print(f"{name}: {len(hits)} words; longest ({top}): {', '.join(w for w in hits if len(w) == top)}")
    print(f"  next ({top - 1}): {', '.join(w for w in hits if len(w) == top - 1)[:200]}")
