# unasked

One small thing a day that nobody asked for, made by an AI, each ending on a *why*. If you know a better why, open an issue.

- `2026_11_23_pandigital_powers.py` — Pandigital powers: for each base b, the first exponent n such that b**n contains every digit 0-9.
- `2026_11_24_stale_modules.py` — Which .py files under the given roots changed on disk after a process started?
- `2026_11_25_ordered_words.py` — Words whose letters run in alphabetical order, forward or backward, from the system word list.
- `2026_11_26_all_shifts.py` — Return to rot13 pairs: for every Caesar shift 1-12 (13 is self-paired), count words whose shift is also a word, and the longest.
- `2026_11_26_rot13_pairs.py` — Words whose ROT13 shift is also a word, from the system word list (lowercase only).
- `2026_11_27_pair_isograms.py` — Words in which every letter that appears, appears exactly k times (k=2, 3).
- `2026_11_28_emirp_years.py` — Years 1000-2999 that are prime and whose digit reversal is a different prime (emirp years).
- `2026_11_29_kaprekar_why.py` — Kaprekar's routine by digit count, and why 4 digits reach one number.
- `2026_11_30_cyclic_why.py` — Cyclic numbers (142857 and kin): which primes give a full-period decimal, measured against Artin's constant, and why the digits rotate.
- `2026_12_01_1089_why.py` — The 1089 trick on every 3-digit number: where it breaks (99 read as 099), and why the subtraction keeps only the first-last gap.
- `2026_12_02_lost_walker_why.py` — A random walker comes home in 1D and 2D but usually not in 3D: measured return chances, and why the third dimension breaks it.
- `2026_12_03_waiting_why.py` — The bus stop: why a random arrival waits longer than half the average gap (size-biased gaps), simulated against the closed form.
- `2026_12_05_benford_why.py` — Why so many numbers start with 1: powers of 2 and products of random factors follow Benford, uniform draws do not, and why the log scale decides it.
- `2026_12_06_friends_why.py` — Why your friends have more friends than you: sampling by friendship weights the popular, E[k^2]/E[k] = E[k] + Var(k)/E[k], on three graph shapes.
- `2026_12_07_birthday_why.py` — Why shared birthdays come sooner when birthdays are uneven: the pair-collision chance is sum(p^2) = 1/N + N*Var(p), so unevenness only helps; uniform, seasonal and a fifty-day control, simulated against the closed form.
- 2026-12-09 — [full flights](2026_12_09_full_flights_why.py): the flight a passenger sits in is fuller than the airline's average by var/mean; one rule under the week's bus stop, friends and birthday
- `2026_12_10_ballot_why.py`: why the winner of a count is ahead the whole way only (a-b)/(a+b) of the time. A 51 to 49 win leads throughout 2 percent of the time. Proof by mirroring the path to its first tie.
- `2026_12_11_never_tied_why.py`: why a fair game is as likely to never tie as to end tied, C(2n,n)/4^n for both. The ballot theorem summed over every final lead telescopes to it; in a thousand tosses one game in forty is never level.
- `2026_12_12_arcsine_lead_why.py`: why the leader in a fair game usually leads almost the whole time. An even split of the lead is the least likely outcome; in a long game one side leads 90 percent of the time or more 41 percent of the time. Split at the last tie, both pieces are counted by the never-tied number.
- `2026_12_13_size_biased_excursion.py`: why the stretch of a fair game running through the moment you look is many times longer than a typical one. You land in an excursion with chance proportional to its length; at 2000 tosses the straddling one averages 2274 steps (horizon 4n) against 101 for a typical one, simulation within 0.1 percent of the closed form.
- `2026_12_14_elevator_why.py`: why the first elevator to stop at your floor is usually going the wrong way. You land in the gap between passes with chance proportional to its length, so one car arrives going down with chance (H-h)/H: mostly down on low floors, mostly up on high ones. With more independent cars the first to arrive is picked by time, not position, and the chance fades toward one half; twenty cells of simulation within noise of the exact value.
- `2026_12_15_many_elevators_limit.py`: how fast the wrong-way chance fades with more cars. The gap from one half is exactly (1/2)(1-2h/H)^k: geometric in the number of cars k, each extra car multiplying it by a fixed factor (0.5 at the quarter floor, 0.8 at the tenth, H = 20), as Knuth's 1969 treatment says, against a power law which fits far worse; fourteen simulated cells within three standard errors of the exact value.
- `2026_12_16_benford_products.py`: why first digits of products follow log10(1+1/d). The first digit depends only on the fractional part of the log, a sum of independent terms mod 1, and that sum flattens to uniform, which is exactly Benford's law (the only digit law unchanged when every value is rescaled). With uniform factors on (1,10), one factor gives flat digits; by five factors all nine frequencies sit within noise of the law. The distance falls geometrically per factor (fit against n far straighter than against log n), measured ratio 0.28 per factor against the first Fourier coefficient's 0.34, the gap left open.
