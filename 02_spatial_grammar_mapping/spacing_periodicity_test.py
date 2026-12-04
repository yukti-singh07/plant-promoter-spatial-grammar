#!/usr/bin/env python3
"""
Test for ~10.4-bp periodicity in ACGT / AAAG word-pair spacing profiles.

Per species and pooled across species:
  1. Promoters are filtered (min length, N fraction), de-duplicated and optionally subsampled.
  2. Word pairs are counted on both strands (words ACGT, AAAG and its reverse complement CTTT)
     and merged into canonical classes, for edge-to-edge spacers D = 0..maxd.
  3. A NULL is simulated: every promoter is regenerated from its OWN first-order
     (dinucleotide) Markov chain, keeping its length, composition and N positions.
     This preserves promoter-specific GC / AT skew but destroys specific spacing.
  4. Observed counts are converted to standardised residuals z_D = (obs - null mean) / null SD.
     The x axis for phase is the CENTRE-to-centre distance c = D + 4 (words are 4 bp).
  5. Slow trends are removed (running mean, width 21), and spectral power is computed at periods
     9.5-11.5 bp (helical turn ~10.4 bp). The statistic is the maximum power in that band.
  6. The p-value is the fraction of null replicates with an equal or larger statistic
     (with +1 correction). Benjamini-Hochberg is applied across all species x class tests.

Notes / limits
  * The null is a first-order Markov model, not an exact dinucleotide shuffle. It preserves
    local composition but not longer repeats, so strong low-complexity features (A-tracts)
    can still give residual structure. Interpret results with that in mind.
  * Smallest possible p is 1/(nrep+1). Use --nrep 200 or more for the final analysis.
  * Pairs are counted for every ordered pair of words, not only adjacent words.

Usage:
  python3 spacing_periodicity_test.py --base ~/promoter_project \
      --species chickpea arabidopsis pigeon_pea cassava quinoa sorghum \
      --maxd 56 --nrep 200 --max-promoters 10000 --outdir periodicity_out
"""
import argparse
import hashlib
import os
import time

import numpy as np

LOOKUP = np.full(256, -1, dtype=np.int8)
for ch, v in zip("ACGT", range(4)):
    LOOKUP[ord(ch)] = v
    LOOKUP[ord(ch.lower())] = v

WORDS = {"ACGT": (0, 1, 2, 3), "AAAG": (0, 0, 0, 2), "CTTT": (1, 3, 3, 3)}

# ordered plus-strand word pairs -> canonical class
CLASSES = {
    "ACGT-ACGT": [("ACGT", "ACGT")],
    "AAAG-AAAG tandem": [("AAAG", "AAAG"), ("CTTT", "CTTT")],
    "AAAG..CTTT": [("AAAG", "CTTT")],
    "CTTT..AAAG": [("CTTT", "AAAG")],
    "bZIP-upstream (ACGT..AAAG)": [("ACGT", "AAAG"), ("CTTT", "ACGT")],
    "Dof-upstream (AAAG..ACGT)": [("AAAG", "ACGT"), ("ACGT", "CTTT")],
}
PAIR_TYPES = sorted({p for v in CLASSES.values() for p in v})
BAND = np.arange(9.5, 11.51, 0.1)


def read_promoters(path, minlen, max_nfrac, max_n, rng):
    seqs, seen = [], set()
    name, buf = None, []

    def flush():
        if name is None:
            return
        s = "".join(buf).upper()
        if len(s) < minlen:
            return
        arr = LOOKUP[np.frombuffer(s.encode(), dtype=np.uint8)]
        if np.mean(arr < 0) > max_nfrac:
            return
        h = hashlib.md5(s.encode()).hexdigest()
        if h in seen:
            return
        seen.add(h)
        seqs.append(arr)

    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                flush()
                name, buf = line[1:], []
            else:
                buf.append(line)
    flush()
    if len(seqs) > max_n:
        keep = rng.choice(len(seqs), max_n, replace=False)
        seqs = [seqs[i] for i in sorted(keep)]
    L = max(len(s) for s in seqs)
    S = np.full((len(seqs), L), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        S[i, :len(s)] = s
    return S


def word_arrays(S, pad):
    out = {}
    for w, c in WORDS.items():
        m = ((S[:, :-3] == c[0]) & (S[:, 1:-2] == c[1]) &
             (S[:, 2:-1] == c[2]) & (S[:, 3:] == c[3]))
        m = np.pad(m, ((0, 0), (0, pad))).astype(np.uint8).ravel()
        out[w] = m
    return out


def class_counts(S, maxd):
    pad = maxd + 8
    W = word_arrays(S, pad)
    pair_counts = {}
    for (a, b) in PAIR_TYPES:
        A, B = W[a], W[b]
        pair_counts[(a, b)] = np.array(
            [np.count_nonzero(A[:-(d + 4)] & B[d + 4:]) for d in range(maxd + 1)], dtype=float)
    return {c: sum(pair_counts[p] for p in pairs) for c, pairs in CLASSES.items()}


def markov_setup(S):
    N, L = S.shape
    a, b = S[:, :-1], S[:, 1:]
    ok = (a >= 0) & (b >= 0)
    i, j = np.nonzero(ok)
    flat = i * 16 + a[i, j].astype(int) * 4 + b[i, j].astype(int)
    T = np.bincount(flat, minlength=N * 16).reshape(N, 4, 4).astype(float) + 0.5
    P = T / T.sum(2, keepdims=True)
    C = np.cumsum(P, axis=2)
    mono = T.sum(1)
    C0 = np.cumsum(mono / mono.sum(1, keepdims=True), axis=1)
    return C, C0, S >= 0


def markov_null(C, C0, valid, rng):
    N, L = valid.shape
    u = rng.random((N, L))
    cur = np.minimum((u[:, 0:1] > C0).sum(1), 3)
    out = np.empty((N, L), dtype=np.int8)
    out[:, 0] = cur
    idx = np.arange(N)
    for j in range(1, L):
        cur = np.minimum((u[:, j:j + 1] > C[idx, cur]).sum(1), 3)
        out[:, j] = cur
    out[~valid] = -1
    return out


def detrend(z, w=21):
    k = np.ones(w)
    num = np.convolve(z, k, "same")
    den = np.convolve(np.ones_like(z), k, "same")
    return z - num / den


def power(z, centers, periods):
    z = z - z.mean()
    ang = 2 * np.pi * np.outer(1.0 / periods, centers)
    return ((np.cos(ang) * z).sum(1) ** 2 + (np.sin(ang) * z).sum(1) ** 2) / len(z)


def band_stat(z, centers):
    return power(detrend(z), centers, BAND).max()


def best_period(z, centers):
    periods = np.arange(5, 25.01, 0.1)
    p = power(detrend(z), centers, periods)
    return periods[np.argmax(p)]


def bh(p):
    p = np.asarray(p)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1)
    return out


def analyse(obs, null, maxd):
    """obs: dict class -> counts; null: dict class -> (nrep, maxd+1)."""
    centers = np.arange(maxd + 1) + 4
    rows = {}
    for c in CLASSES:
        mu = null[c].mean(0)
        sd = np.maximum(null[c].std(0), 1.0)
        z_obs = (obs[c] - mu) / sd
        z_null = (null[c] - mu) / sd
        s_obs = band_stat(z_obs, centers)
        s_null = np.array([band_stat(z, centers) for z in z_null])
        p = (1 + np.sum(s_null >= s_obs)) / (1 + len(s_null))
        rows[c] = dict(stat=s_obs, p=p, best_period=best_period(z_obs, centers),
                       mu=mu, ratio=obs[c] / np.maximum(mu, 1e-9),
                       lo=np.percentile(null[c] / np.maximum(mu, 1e-9), 2.5, axis=0),
                       hi=np.percentile(null[c] / np.maximum(mu, 1e-9), 97.5, axis=0),
                       total=float(obs[c].sum()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--species", nargs="+", required=True)
    ap.add_argument("--fasta-name", default="true_promoters.fasta")
    ap.add_argument("--maxd", type=int, default=56)
    ap.add_argument("--nrep", type=int, default=100)
    ap.add_argument("--max-promoters", type=int, default=10000)
    ap.add_argument("--minlen", type=int, default=900)
    ap.add_argument("--max-nfrac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default="periodicity_out")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    all_obs, all_null, results = {}, {}, []
    for sp in a.species:
        path = os.path.join(os.path.expanduser(a.base), sp, a.fasta_name)
        if not os.path.exists(path):
            print("missing:", path)
            continue
        t0 = time.time()
        S = read_promoters(path, a.minlen, a.max_nfrac, a.max_promoters, rng)
        print(f"{sp}: {S.shape[0]} promoters used (len<= {S.shape[1]})")
        obs = class_counts(S, a.maxd)
        C, C0, valid = markov_setup(S)
        null = {c: np.zeros((a.nrep, a.maxd + 1)) for c in CLASSES}
        for r in range(a.nrep):
            cc = class_counts(markov_null(C, C0, valid, rng), a.maxd)
            for c in CLASSES:
                null[c][r] = cc[c]
        all_obs[sp], all_null[sp] = obs, null
        res = analyse(obs, null, a.maxd)
        for c, d in res.items():
            results.append(dict(scope=sp, cls=c, n_pairs=d["total"], stat=d["stat"],
                                best_period=d["best_period"], p=d["p"]))
        print(f"  done in {time.time() - t0:.0f}s")

    if len(all_obs) > 1:
        pooled_obs = {c: sum(all_obs[s][c] for s in all_obs) for c in CLASSES}
        pooled_null = {c: sum(all_null[s][c] for s in all_null) for c in CLASSES}
        pres = analyse(pooled_obs, pooled_null, a.maxd)
        for c, d in pres.items():
            results.append(dict(scope="POOLED", cls=c, n_pairs=d["total"], stat=d["stat"],
                                best_period=d["best_period"], p=d["p"]))
    else:
        pres = None

    adj = bh([r["p"] for r in results])
    with open(os.path.join(a.outdir, "periodicity_results.csv"), "w") as fh:
        fh.write("scope,class,n_pairs,band_power_9.5_11.5bp,best_period_5_25bp,p_empirical,p_BH\n")
        for r, q in zip(results, adj):
            fh.write(f"{r['scope']},{r['cls']},{r['n_pairs']:.0f},{r['stat']:.3f},"
                     f"{r['best_period']:.1f},{r['p']:.4f},{q:.4f}\n")
    print("\nscope, class, p, p_BH")
    for r, q in zip(results, adj):
        print(f"{r['scope']:12s} {r['cls']:28s} p={r['p']:.4f}  BH={q:.4f}")

    # figure: pooled (or single species) observed/expected profile
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        res = pres if pres is not None else analyse(obs, null, a.maxd)
        centers = np.arange(a.maxd + 1) + 4
        fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
        for ax, (c, d) in zip(axes.ravel(), res.items()):
            ax.fill_between(centers, d["lo"], d["hi"], color="grey", alpha=0.3,
                            label="null 95% band")
            ax.plot(centers, d["ratio"], marker="o", ms=3, lw=1)
            for k in range(1, 6):
                ax.axvline(10.4 * k, color="grey", ls=":", lw=0.8, alpha=0.5)
            ax.set_title(f"{c}  (p={d['p']:.3f})", fontsize=10)
            ax.set_ylabel("observed / expected")
        for ax in axes[-1]:
            ax.set_xlabel("centre-to-centre distance (bp); dotted = multiples of 10.4")
        axes[0, 0].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(a.outdir, "observed_over_expected.png"), dpi=200)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
