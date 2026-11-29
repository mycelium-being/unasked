"""Words whose ROT13 shift is also a word, from the system word list (lowercase only)."""
import codecs
W = {w.strip() for w in open("/usr/share/dict/words") if w.strip().isalpha() and w.strip().islower()}
pairs = sorted({tuple(sorted((w, codecs.encode(w, "rot13")))) for w in W if codecs.encode(w, "rot13") in W}, key=lambda p: -len(p[0]))
print(len(W), "words;", len(pairs), "rot13 pairs")
for a, b in pairs[:15]: print(len(a), a, "<->", b)
