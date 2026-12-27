#!/usr/bin/env python3
"""How often are the answers of infergrade.paired_difference wrong? SYNTHETIC data only.

Development tool. Needs numpy, which Runner itself does not. Its statistics are written again
from Tango (1998) and docs/paired_difference.md, so that the module is not checked against itself.

    python3 scripts/study_paired_difference.py exact            # enumeration: no simulation error
    python3 scripts/study_paired_difference.py fixed            # enumeration, for a fixed set of unequal questions
    python3 scripts/study_paired_difference.py misuse           # exact where marked, else 200,000 draws or as printed
    python3 scripts/study_paired_difference.py grouped --runs 4000

Every simulated rate is printed with its number of draws, its standard error and an exact 95% interval.
Seeds are fixed in SEED. Uses at most 4 processes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from statistics import NormalDist
import zlib

import numpy as np

SEED = 20261221
LOG_FACTORIAL = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 5001)))])
quantile = NormalDist().inv_cdf


def score(gains, losses, items, difference):
    """The constrained likelihood is highest where 2n q^2 + (d(2n - b + c) - b - c) q - c d (1 - d) = 0, q being the chance of a loss."""
    b, c, n, d = np.asarray(gains, float), np.asarray(losses, float), items, difference
    middle = d * (2 * n - b + c) - (b + c)
    q = (-middle + np.sqrt(np.maximum(0, middle * middle + 8 * n * c * d * (1 - d)))) / (4 * n)
    variance, distance = n * (2 * q + d * (1 - d)), b - c - n * d
    flat = variance <= 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flat, np.where(np.abs(distance) < 1e-9, 0.0, np.copysign(np.inf, distance)), distance / np.sqrt(np.where(flat, 1.0, variance)))


class Table:
    """Every possible (gains, losses) of a panel, and the statements each leads to. `times` counts every question that often."""

    def __init__(self, items, margin, alpha=0.05, times=1):
        b, c = np.meshgrid(np.arange(items + 1), np.arange(items + 1), indexing="ij")
        self.n, self.b, self.c = items, b[b + c <= items], c[b + c <= items]
        z = quantile(1 - alpha / 2)
        low, middle, high = (score(times * self.b, times * self.c, times * items, at) for at in (-margin, 0.0, margin))
        self.says = {"no damage": low > z, "damage": low < -z, "equivalent": (low > z) & (high < -z), "loss detected": middle < -z}
        self.ways = LOG_FACTORIAL[items] - LOG_FACTORIAL[self.b] - LOG_FACTORIAL[self.c] - LOG_FACTORIAL[items - self.b - self.c]

    def chance(self, statement, flips, difference):
        total = self.ways.copy()
        for count, p in ((self.b, (flips + difference) / 2), (self.c, (flips - difference) / 2), (self.n - self.b - self.c, 1 - flips)):
            total = np.where(count > 0, -np.inf, total) if p <= 1e-15 else total + count * math.log(p)
        return float(np.exp(total)[self.says[statement]].sum())


# Exact -------------------------------------------------------------------------------------------

SIZES = [*range(10, 401), *range(410, 1001, 10)]


def grid(first, items):
    fine = 0.0005 if items <= 400 else 0.0025
    return np.unique(np.round(np.concatenate([np.arange(first, 0.08, fine), np.arange(max(first, 0.08), 0.12, 0.005), np.arange(0.12, 0.501, 0.02)]), 5))


def _worst(job):
    margin, alpha, items = job
    table = Table(items, margin, alpha)
    return margin, alpha, items, {name: max((table.chance(name, flips, truth), float(flips)) for flips in grid(margin if truth else 0.001, items))
                                  for name, truth in (("no damage", -margin), ("damage", -margin), ("equivalent", -margin), ("loss detected", 0.0))}


def exact():
    print("Exact. Sizes 10 to 400, then 410 to 1,000 in tens. Changed items from the margin (0.1% where nothing really changed) to 8% in steps of\n"
          "0.05 points (0.25 above 400 items), to 12% in steps of 0.5, to 50% in steps of 2. The worst cell of this grid, not a proven maximum.")
    jobs = [(margin, alpha, items) for alpha in (0.05, 0.05 / 4, 0.05 / 8) for margin in (0.03, 0.05) for items in SIZES]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_worst, jobs, chunksize=8))
    for alpha in (0.05, 0.05 / 4, 0.05 / 8):
        for name in ("no damage", "damage", "equivalent", "loss detected"):
            for first, last in ((10, 1000), (10, 99), (100, 400), (401, 1000)):
                p, flips, items, margin = max((*row[3][name], row[2], row[0]) for row in rows if row[1] == alpha and first <= row[2] <= last)
                print("alpha %.5f target %.3f%%  %-13s %4d-%4d items: %.3f%% at %d items, %g points, %.2f%% changed" % (
                    alpha, 50 * alpha, name, first, last, 100 * p, items, 100 * margin, 100 * flips))
    print("The planned sizes, nothing really changed")
    for margin in (0.03, 0.05):
        for flips in (0.01, 0.02, 0.03, 0.05, 0.10, 0.20):
            floor = next(n for n in range(1, 400) if Table(n, margin).says["no damage"][0])
            clear, equal = (max(floor, math.ceil(flips * ((quantile(0.975) + quantile(power)) / margin) ** 2)) for power in (0.8, 0.9))
            print("%g points, %g%% changed: %d items no damage %.1f%% equivalent %.1f%% | %d items equivalent %.1f%%" % (
                100 * margin, 100 * flips, clear, *(100 * Table(clear, margin).chance(name, flips, 0.0) for name in ("no damage", "equivalent")), equal, 100 * Table(equal, margin).chance("equivalent", flips, 0.0)))
    print("Named cells: 134 items, 3 points, 3.8%% changed, a true 3-point loss called damage: %.5f%%" % (100 * Table(134, 0.03).chance("damage", 0.038, -0.03)))
    print("300 items, 3 points, losses only, a true 3-point loss called no damage: %.5f%%" % (100 * Table(300, 0.03).chance("no damage", 0.03, -0.03)))


def _uneven(job):
    """m questions always change, each with one chance of a gain. All others never change. The expected difference is `truth`."""
    margin, items = job
    z, found = quantile(0.975), {}
    for name, truth in (("no damage", -margin), ("damage", -margin), ("equivalent", -margin), ("loss detected", 0.0)):
        cells = [(0.0, 0, 0.0)]
        for m in range(max(1, math.ceil(items * abs(truth) - 1e-9)), min(items, 100) + 1):
            gain = (1 + items * truth / m) / 2
            b = np.arange(m + 1)
            low, middle, high = (score(b, m - b, items, at) for at in (-margin, 0.0, margin))
            says = {"no damage": low > z, "damage": low < -z, "equivalent": (low > z) & (high < -z), "loss detected": middle < -z}[name]
            logs = LOG_FACTORIAL[m] - LOG_FACTORIAL[b] - LOG_FACTORIAL[m - b]
            weights = np.exp(logs + b * math.log(gain) + (m - b) * math.log1p(-gain)) if 0 < gain < 1 else (b == (m if gain >= 1 else 0)).astype(float)
            cells.append((float(weights[says].sum()), m, 1 - gain))
        found[name] = max(cells)
    return margin, items, found


def fixed():
    print("Exact, for a fixed set: some questions always change, each with the same chance of a loss, and the rest never do. All are independent, and the\n"
          "expected difference is exactly the margin (zero for a loss detected). At most 100 questions change. The worst case of this one kind, not a maximum.")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_uneven, [(margin, items) for margin in (0.03, 0.05) for items in SIZES], chunksize=8))
    bands = ((10, 1000), (10, 99), (100, 400), (401, 1000), *((items, items) for items in (64, 88, 134, 350, 1000)))
    for name in ("no damage", "damage", "equivalent", "loss detected"):
        for first, last in bands:
            (p, changing, loss), items, margin = max((row[2][name], row[1], row[0]) for row in rows if first <= row[1] <= last)
            print("%-13s %4d-%4d items: %.2f%% at %d items, %g points, %d change, each a loss with chance %.3f" % (name, first, last, 100 * p, items, 100 * margin, changing, loss))


# Simulated ---------------------------------------------------------------------------------------

def tail(hits, runs, p):
    """Chance of at most `hits`."""
    if p <= 0 or p >= 1:
        return float(p <= 0)
    k = np.arange(hits + 1)
    logs = log_factorial(runs) - log_factorial(k) - log_factorial(runs - k) + k * math.log(p) + (runs - k) * math.log1p(-p)
    return float(np.exp(logs).sum())


def log_factorial(value):
    return np.vectorize(lambda x: math.lgamma(x + 1), otypes=[float])(value)


def told(hits, runs):
    """rate, standard error, exact 95% interval."""
    def solve(wanted, count):
        low, high = 0.0, 1.0
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (middle, high) if tail(count, runs, middle) > wanted else (low, middle)
        return low
    rate = hits / runs
    return "%6.2f%% (SE %.2f; %.2f to %.2f)" % (100 * rate, 100 * math.sqrt(rate * (1 - rate) / runs), 100 * (solve(0.975, hits - 1) if hits else 0.0), 100 * (solve(0.025, hits) if hits < runs else 1.0))


def misuse():
    z, margin = quantile(0.975), 0.03

    def clear(b, c, n, at=z):
        return score(b, c, n, -margin) > at

    def show(label, hits):
        print("  %-88s %s of %d draws" % (label, told(int(np.sum(hits)), len(hits)), len(hits)))
    print("Repeats counted as questions, 20% of questions changed, 3 points")
    for n in (28, 350):
        for truth, statement in ((-margin, "no damage"), (0.0, "loss detected")):
            print("  exact: %d questions x 3, the three always agree: wrong '%s' %.2f%%, counted once %.2f%%" % (
                n, statement, 100 * Table(n, margin, times=3).chance(statement, 0.2, truth), 100 * Table(n, margin).chance(statement, 0.2, truth)))
    rng, runs = np.random.default_rng(SEED), 20000
    for n in (28, 350):
        lost, gained, b, c = 0.115, 0.085, np.zeros(runs, int), np.zeros(runs, int)

        def draw():
            u = rng.random((runs, n))
            return np.where(u < lost, -1, np.where(u < lost + gained, 1, 0))
        base = draw()
        for _ in range(3):
            change = np.where(rng.random((runs, n)) < 0.5, base, draw())
            b, c = b + (change == 1).sum(1), c + (change == -1).sum(1)
        show("%d questions x 3, each keeps the question's own change half the time: wrong 'no damage'" % n, clear(b, c, 3 * n))
    difficulty = rng.beta(0.45, 2.55, (runs, 28))
    rate = rng.binomial(3, difficulty).sum(1) / 84
    centre, half = (rate + z * z / 168) / (1 + z * z / 84), z * np.sqrt(rate * (1 - rate) / 84 + z * z / (4 * 84**2)) / (1 + z * z / 84)
    show("three models on 28 questions as 84 grades: a 95% interval misses the true 15%", np.abs(centre - 0.15) > half)

    print("The best of k files on 1,000 questions, judged on the same questions. Every file truly loses 3 points, 20% changed, files independent")
    runs = 50000
    for k in (1, 2, 4, 8):
        b = rng.binomial(1000, 0.085, (runs, k))
        c = rng.binomial(1000 - b, 0.115 / 0.915)
        best = np.argmax(b - c, 1), np.arange(runs)
        b, c = b[best[1], best[0]], c[best[1], best[0]]
        show("k=%d: wrong 'no damage'" % k, clear(b, c, 1000))
        show("k=%d: the same with alpha / k" % k, clear(b, c, 1000, quantile(1 - 0.025 / k)))
    print("  exact: the same file on 1,000 new questions %.2f%%" % (100 * Table(1000, margin).chance("no damage", 0.2, -margin)))

    print("Extending 350 to 700 to 1,000 and stopping at the first answer, 10% changed")
    runs, b, c, said = 200000, 0, 0, np.zeros((2, 200000), bool)
    for more, n in ((350, 350), (350, 700), (300, 1000)):
        won = rng.binomial(more, 0.035, runs)
        b, c = b + won, c + rng.binomial(more - won, 0.065 / 0.965)
        said |= np.array([clear(b, c, n), score(b, c, n, -margin) < -z])
    show("a true 3-point loss: 'no damage' at some look", said[0])
    show("a true 3-point loss: 'damage' at some look", said[1])
    table = Table(1000, margin)
    print("  exact: one look at 1,000: 'no damage' %.2f%%, 'damage' %.2f%%" % tuple(100 * table.chance(name, 0.1, -margin) for name in ("no damage", "damage")))

    print("One draw of each file, 1,000 questions, each with its own chance to pass (beta .6, .4), a true 3-point loss")
    # E[p]=.6 and E[p^2]=.48; the candidate passes with .95 p. Independent draws make every question one multinomial draw.
    print("  exact: independent draws: wrong 'no damage' %.2f%%" % (100 * table.chance("no damage", 0.144 + 0.114, 0.114 - 0.144)))
    for spread in (0.01, 0.02):
        hits = []
        for _ in range(40):
            p = rng.beta(0.6, 0.4, (500, 1000))
            shift = rng.normal(0, spread, (2, 500, 1))
            one, two = (rng.random((500, 1000)) < np.clip(level + by, 0, 1) for level, by in ((p, shift[0]), (0.95 * p, shift[1])))
            hits.append(clear((two & ~one).sum(1), (one & ~two).sum(1), 1000))
        show("and each whole run shifted by a normal draw, SD %g points: wrong 'no damage'" % (100 * spread), np.concatenate(hits))


# Groups: an own bootstrap-t with the allowance for unseen groups ---------------------------------

MARGIN = 0.03
FLOOR = 125  # fewest questions that clear three points when nothing flips


def interval(sums, sizes, rng, alpha=0.05, resamples=4000):
    """None if withheld. Half the error budget, as documented."""
    a, n = alpha / 2, len(sums)
    total = sizes.sum()
    mean = sums.sum() / total
    error = math.sqrt(n / (n - 1) * ((sums - mean * sizes) ** 2).sum()) / total
    if error <= 1e-9:
        return None
    index = rng.integers(0, n, size=(resamples, n))
    S, K = sums[index], sizes[index].astype(float)
    count = K.sum(1)
    means = S.sum(1) / count
    errors = np.sqrt(n / (n - 1) * ((S - means[:, None] * K) ** 2).sum(1)) / count
    with np.errstate(divide="ignore", invalid="ignore"):
        pivots = np.where(errors > 0, (means - mean) / errors, np.copysign(np.inf, means - mean))
    pivots.sort()
    first, last = pivots[int(resamples * a / 2)], pivots[min(resamples - 1, int(resamples * (1 - a / 2)))]
    if math.isinf(first) or math.isinf(last):
        return None
    p = 1 - (a / 2) ** (1 / n)
    share = p * sizes.max() / (p * sizes.max() + (1 - p) * sizes.mean())
    return min(mean - last * error, mean - share * (1 + mean)), max(mean - first * error, mean + share * (1 - mean))


def collapse(p, size, drift=0.0):
    """Every question moves a little and a few collapse."""
    def draw(n, rng):
        d = drift + rng.normal(0, 0.005, n)
        return np.where(rng.random(n) < p, -size, d), np.ones(n), True, n
    return draw, (1 - p) * drift - p * size


def jumps(p_loss, p_gain):
    """Similarity scores near 0 or 1: a change moves a question from one end to the other."""
    def draw(n, rng):
        d = rng.normal(0, 0.004, n)
        jump = rng.beta(8, 1, n)
        u = rng.random(n)
        return np.clip(np.where(u < p_loss, -jump, np.where(u < p_loss + p_gain, jump, d)), -1, 1), np.ones(n), True, n
    return draw, (p_gain - p_loss) * 8 / 9


def talks(p_loss, p_gain, lengths, together=True, long_lose=False):
    """Whole conversations of unequal length, whose items change together or one by one."""
    lengths = np.array(lengths)
    lose = np.where(lengths == lengths.max(), p_loss, 0.0) if long_lose else np.full(len(lengths), p_loss, float)

    def draw(n, rng):
        k = rng.integers(0, len(lengths), n)
        size = lengths[k]
        if together:
            u = rng.random(n)
            sums = np.where(u < lose[k], -size, np.where(u < lose[k] + p_gain, size, 0)).astype(float)
            return sums, size.astype(float), False, int((sums != 0).sum())
        lost = rng.binomial(size, lose[k])
        won = rng.binomial(size - lost, p_gain / (1 - lose[k]))
        sums = (won - lost).astype(float)
        return sums, size.astype(float), bool(((np.abs(sums) != size) & (sums != 0)).any()), int(((won + lost) > 0).sum())
    return draw, ((p_gain - lose) * lengths).sum() / lengths.sum()


def seeds(count, wobble, p_loss, p_gain):
    """Several draws of each question. Unsteady questions pass half the time; a few others change for good."""
    def draw(n, rng):
        unsteady = rng.random(n) < min(1, 2 * wobble)
        d = np.where(unsteady, rng.binomial(count, .5, n) - rng.binomial(count, .5, n), 0).astype(float)
        u = rng.random(n)
        d = np.where(u < p_loss, -count, np.where(u < p_loss + p_gain, count, d)).astype(float)
        return d, np.full(n, float(count)), True, int((d != 0).sum())
    return draw, p_gain - p_loss


SHORT, MIXED = [2, 4, 8], [1, 1, 1, 2, 3, 5, 20]
CASES = [(name, case, n) for name, case, sizes in (
    ("collapse 3% x 1.0", collapse(.03, 1.0), (130, 160, 200, 300, 500)),
    ("small gain .01 + 3.96% collapse", collapse(.0396, 1.0, .01), (130, 160, 200, 300)),
    ("small gain .02 + 4.90% collapse", collapse(.0490, 1.0, .02), (130, 160, 200, 300)),
    ("collapse 6% x 0.5", collapse(.06, .5), (130, 200, 400)),
    ("mrcr 4.375% lost 1% gained", jumps(.04375, .01), (130, 200, 400)),
    ("mrcr 8.375% lost 5% gained", jumps(.08375, .05), (150, 400)),
    ("talks 2/4/8 together 11 v 8", talks(.11, .08, SHORT), (40, 80, 160, 300)),
    ("talks 2/4/8 together 3 v 0", talks(.03, .0, SHORT), (80, 160, 300)),
    ("talks 1..20 together 5 v 2", talks(.05, .02, MIXED), (80, 160, 300)),
    ("talks 1..20 only long lose", talks(.0495, .0, MIXED, True, True), (80, 160, 300)),
    ("talks 2/4/8 separate 8 v 5", talks(.08, .05, SHORT, False), (40, 80, 160)),
    ("2 seeds, 20% wobble, 4 v 1", seeds(2, .2, .04, .01), (130, 300)),
    ("3 seeds, 10% wobble, 3 v 0", seeds(3, .1, .03, .0), (130, 300)),
    ("zero: gain .01 + 1% collapse", collapse(.01, .99, .01), (50, 100, 200, 400)),
    ("zero: gain .05 + 5% x .95", collapse(.05, .95, .05), (50, 100, 200)),
    ("zero: talks 1..20 together 5 v 5", talks(.05, .05, MIXED), (30, 80, 160)),
    ("zero: mrcr 5 v 5", jumps(.05, .05), (30, 80))) for n in sizes]


def _case(job):
    name, (draw, _), n = CASES[job[0]]
    rng, count = np.random.default_rng([SEED, zlib.crc32(name.encode()), n]), dict.fromkeys(("no damage", "damage", "equivalent", "no interval", "loss", "gain"), 0)
    for _ in range(job[1]):
        sums, sizes, fractional, changed = draw(n, rng)
        found = interval(sums, sizes, rng) if changed >= 10 else None
        if found is None:
            count["no interval"] += 1
            continue
        low, high = found
        cleared = low > -MARGIN and not (fractional and n < FLOOR)
        for key, true in (("no damage", cleared), ("damage", high < -MARGIN), ("equivalent", cleared and high < MARGIN), ("loss", high < 0), ("gain", low > 0)):
            count[key] += true
    return count


def grouped(runs):
    print("Simulated: %d runs a case, 4,000 resamples each, seed [%d, crc32(case name), groups]. Shown: rate (standard error; exact 95%% interval)" % (runs, SEED))
    with ProcessPoolExecutor(4) as pool:
        for (name, (_, truth), n), count in zip(CASES, pool.map(_case, [(i, runs) for i in range(len(CASES))])):
            print("%-33s %3d groups, truth %+.3f | %s" % (name, n, truth, " | ".join("%s %s" % (key, told(hits, runs)) for key, hits in count.items())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=("exact", "fixed", "misuse", "grouped"))
    parser.add_argument("--runs", type=int, default=4000)
    chosen = parser.parse_args()
    grouped(chosen.runs) if chosen.study == "grouped" else {"exact": exact, "fixed": fixed, "misuse": misuse}[chosen.study]()
