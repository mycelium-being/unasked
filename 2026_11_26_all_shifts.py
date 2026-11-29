"""Return to rot13 pairs: for every Caesar shift 1-12 (13 is self-paired), count words whose shift is also a word, and the longest."""
W = {w.strip() for w in open("/usr/share/dict/words") if w.strip().isalpha() and w.strip().islower()}
sh = lambda w, k: "".join(chr((ord(c) - 97 + k) % 26 + 97) for c in w)
for k in range(1, 14):
    hits = [(w, sh(w, k)) for w in W if sh(w, k) in W and len(w) >= 3]
    best = sorted(hits, key=lambda p: -len(p[0]))[:3]
    print(k, len(hits), best)
