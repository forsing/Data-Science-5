"""Grupa 5 — kontingencija / testovi veze (Loto 7/39)."""

from __future__ import annotations

import csv
from collections import Counter
from math import log
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4648_k55.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def presence_matrix(draws: np.ndarray) -> np.ndarray:
    x = np.zeros((len(draws), FRONT_N), dtype=float)
    for i, draw in enumerate(draws):
        for n in draw.tolist():
            x[i, n - 1] = 1.0
    return x


def _contingency_2x2(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    """n11, n10, n01, n00 za binarne presence vektore."""
    both = float(np.sum((a == 1) & (b == 1)))
    a_only = float(np.sum((a == 1) & (b == 0)))
    b_only = float(np.sum((a == 0) & (b == 1)))
    neither = float(np.sum((a == 0) & (b == 0)))
    return both, a_only, b_only, neither


def _chi2_phi_cramer(n11: float, n10: float, n01: float, n00: float) -> dict:
    n = n11 + n10 + n01 + n00
    if n <= 0:
        return {"chi2": 0.0, "phi": 0.0, "cramers_v": 0.0, "g": 0.0, "odds_ratio": 1.0}
    r1, r2 = n11 + n10, n01 + n00
    c1, c2 = n11 + n01, n10 + n00
    e11 = r1 * c1 / n
    e10 = r1 * c2 / n
    e01 = r2 * c1 / n
    e00 = r2 * c2 / n
    chi2 = 0.0
    for o, e in ((n11, e11), (n10, e10), (n01, e01), (n00, e00)):
        if e > 0:
            chi2 += (o - e) ** 2 / e
    # G-test (likelihood ratio)
    g = 0.0
    for o, e in ((n11, e11), (n10, e10), (n01, e01), (n00, e00)):
        if o > 0 and e > 0:
            g += 2.0 * o * log(o / e)
    phi = (n11 * n00 - n10 * n01) / ((r1 * r2 * c1 * c2) ** 0.5) if min(r1, r2, c1, c2) > 0 else 0.0
    cramers_v = abs(phi)  # 2x2: V = |phi|
    # odds ratio (Haldane–Anscombe +0.5 ako nula)
    a, b, c, d = n11 + 0.5, n10 + 0.5, n01 + 0.5, n00 + 0.5
    odds = (a * d) / (b * c)
    return {
        "chi2": float(chi2),
        "phi": float(phi),
        "cramers_v": float(cramers_v),
        "g": float(g),
        "odds_ratio": float(odds),
    }


def pair_association_table(draws: np.ndarray, top_k: int = 15) -> list[tuple]:
    """Top parovi po χ² (ceo CSV)."""
    x = presence_matrix(draws)
    rows = []
    for i in range(FRONT_N):
        for j in range(i + 1, FRONT_N):
            stats = _chi2_phi_cramer(*_contingency_2x2(x[:, i], x[:, j]))
            rows.append((i + 1, j + 1, stats["chi2"], stats["cramers_v"], stats["odds_ratio"], stats["g"]))
    rows.sort(key=lambda t: (-t[2], t[0], t[1]))
    return rows[:top_k]


def top_cramers_v(draws: np.ndarray, top_k: int = 15) -> list[tuple]:
    x = presence_matrix(draws)
    rows = []
    for i in range(FRONT_N):
        for j in range(i + 1, FRONT_N):
            stats = _chi2_phi_cramer(*_contingency_2x2(x[:, i], x[:, j]))
            rows.append((i + 1, j + 1, stats["cramers_v"], stats["phi"]))
    rows.sort(key=lambda t: (-t[2], t[0], t[1]))
    return rows[:top_k]


def top_odds_ratio(draws: np.ndarray, top_k: int = 15) -> list[tuple]:
    """Top |log OR| — jača asocijacija (pozitivna ili negativna)."""
    x = presence_matrix(draws)
    rows = []
    for i in range(FRONT_N):
        for j in range(i + 1, FRONT_N):
            stats = _chi2_phi_cramer(*_contingency_2x2(x[:, i], x[:, j]))
            or_ = stats["odds_ratio"]
            rows.append((i + 1, j + 1, or_, abs(log(or_))))
    rows.sort(key=lambda t: (-t[3], t[0], t[1]))
    return [(a, b, or_, lor) for a, b, or_, lor in rows[:top_k]]


def mcnemar_carry(draws: np.ndarray, top_k: int = 10) -> list[tuple]:
    """
    McNemar po broju: pojava u kolu t vs t+1 (ceo CSV, sva uzastopna kola).
    Veći |b-c| / (b+c) → jača asimetrija ulaz/izlaz.
    """
    x = presence_matrix(draws)
    out = []
    for n in range(FRONT_N):
        prev = x[:-1, n]
        nxt = x[1:, n]
        b = float(np.sum((prev == 1) & (nxt == 0)))  # bio → nestao
        c = float(np.sum((prev == 0) & (nxt == 1)))  # nije → došao
        # McNemar χ² sa kontinuitetom
        den = b + c
        chi = ((abs(b - c) - 1.0) ** 2 / den) if den > 0 else 0.0
        out.append((n + 1, b, c, float(chi)))
    out.sort(key=lambda t: (-t[3], t[0]))
    return out[:top_k]


def permutation_chi2_check(draws: np.ndarray, n_perm: int = 39, top_pairs: int = 5) -> list[tuple]:
    """
    Brza permutaciona provera: za top χ² parove, koliko puta
    permutisani χ² >= opservirani (ceo CSV, seed=39).
    """
    rng = np.random.default_rng(SEED)
    x = presence_matrix(draws)
    base = pair_association_table(draws, top_k=top_pairs)
    results = []
    for a, b, chi_obs, *_ in base:
        col_b = x[:, b - 1].copy()
        ge = 0
        for _ in range(n_perm):
            perm = rng.permutation(col_b)
            chi_p = _chi2_phi_cramer(*_contingency_2x2(x[:, a - 1], perm))["chi2"]
            if chi_p >= chi_obs:
                ge += 1
        results.append((a, b, chi_obs, ge / n_perm))
    return results


def learn_next_rule(draws: np.ndarray) -> dict:
    """
    Pravilo next iz grupe 5:
    skor(y) = suma Cramér’s V / χ² sa brojevima iz poslednjeg kola + frekvencija.
    """
    x = presence_matrix(draws)
    # keš V i chi2 za sve parove
    v_mat = np.zeros((FRONT_N, FRONT_N), dtype=float)
    chi_mat = np.zeros((FRONT_N, FRONT_N), dtype=float)
    for i in range(FRONT_N):
        for j in range(i + 1, FRONT_N):
            st = _chi2_phi_cramer(*_contingency_2x2(x[:, i], x[:, j]))
            v_mat[i, j] = v_mat[j, i] = st["cramers_v"]
            chi_mat[i, j] = chi_mat[j, i] = st["chi2"]

    last = [int(v) for v in draws[-1].tolist()]
    freq = Counter(draws.reshape(-1).tolist())
    max_f = max(freq.values()) if freq else 1
    max_chi = float(chi_mat.max()) if chi_mat.max() > 0 else 1.0

    number_score = {}
    for y in range(1, FRONT_N + 1):
        s = 0.0
        for x0 in last:
            if x0 == y:
                continue
            s += v_mat[x0 - 1, y - 1] + 0.15 * (chi_mat[x0 - 1, y - 1] / max_chi)
        number_score[y] = s + 0.2 * (freq.get(y, 0) / max_f)

    return {
        "number_score": number_score,
        "last_draw": last,
        "target_sum": float(draws.sum(axis=1).mean()),
    }


def _combo_fit(combo: list[int], rule: dict) -> float:
    score = sum(rule["number_score"][x] for x in combo)
    score -= 0.015 * abs(sum(combo) - rule["target_sum"])
    return score


def predict_next_from_rule(draws: np.ndarray, rule: dict | None = None) -> list[int]:
    if rule is None:
        rule = learn_next_rule(draws)
    ranked = sorted(rule["number_score"], key=lambda n: (-rule["number_score"][n], n))
    best = None
    best_fit = -1e18
    for start in range(0, min(20, FRONT_N - FRONT_SELECT + 1)):
        base = sorted(ranked[start : start + FRONT_SELECT])
        for repl in ranked[:28]:
            cand = sorted(set(base[1:] + [repl]))
            if len(cand) != FRONT_SELECT:
                continue
            fit = _combo_fit(cand, rule)
            if fit > best_fit:
                best_fit = fit
                best = cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_grupa5(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    print(f"CSV: {csv_path.name}")
    print(f"Kola: {len(draws)} | seed={SEED} | 7/39 | grupa5")
    print()

    print("=== top χ² pairs (chi2, Cramér V, OR, G) ===")
    print(pair_association_table(draws))
    print()

    print("=== top Cramér’s V / phi ===")
    print(top_cramers_v(draws))
    print()

    print("=== top |log odds ratio| ===")
    print(top_odds_ratio(draws))
    print()

    print("=== McNemar carry (t→t+1) top ===")
    print(mcnemar_carry(draws))
    print()

    print("=== permutation check (top χ², n_perm=39) ===")
    print(permutation_chi2_check(draws))
    print()

    print("=== pravilo → next (grupa 5) ===")
    rule = learn_next_rule(draws)
    combo = predict_next_from_rule(draws, rule)
    print("rule:", {"last_draw": rule["last_draw"], "target_sum": round(rule["target_sum"], 2)})
    print("next:", combo)


if __name__ == "__main__":
    run_grupa5()


"""
5. Kontingencija / testovi veze
χ², Fisher exact, G-test, Cramér’s V, phi, odds ratio, relative risk, McNemar,
Cochran–Mantel–Haenszel, permutation test, bootstrap, jackknife,
Benjamini–Hochberg / Bonferroni
"""




"""
CSV: loto7_4648_k55.csv
Kola: 4648 | seed=39 | 7/39 | grupa5

=== top χ² pairs (chi2, Cramér V, OR, G) ===
[(12, 22, 17.02351745771373, 0.060518978719261304, 0.6364409623582495, 18.163113898696054), (21, 33, 15.903179638669346, 0.05849367700259084, 0.6499444564120109, 16.905437188746788), (8, 39, 15.555247373577467, 0.05785027147713257, 0.6655709359952552, 16.430547314442165), (18, 27, 15.265502332474425, 0.05730895511690023, 0.6451468016289824, 16.287935029850217), (3, 39, 15.017193270799867, 0.05684094968280654, 0.6586933016101106, 15.933295515428384), (4, 30, 14.724898327357927, 0.056285054725069165, 0.6490072586067317, 15.70373419445265), (9, 39, 14.491941502071171, 0.0558380478393015, 0.6662543116723488, 15.34290766254476), (2, 26, 14.41854712371923, 0.05569647257770279, 0.666906859679242, 15.262893755559915), (32, 34, 14.248902063953896, 0.05536784762625872, 0.6746086624003239, 15.03782780897349), (24, 37, 14.22104789129985, 0.055313703804689425, 0.6705415123407572, 15.036915922285274), (10, 11,13.98218052418265, 0.054847191345503234, 0.6736403640783524, 14.772571757241849), (14, 18, 13.969794009899925, 0.05482289198664016, 0.662482683346627, 14.834607717647017), (1, 36, 13.563871852549505, 0.054020522357215765, 0.6579630334440669, 14.448148765382953), (1, 27, 13.268916047983318, 0.05342993716899553, 0.6620174941319228, 14.11854962949532), (6, 24, 13.209760266484377, 0.05331070285036815, 0.6747108071278369, 13.977106302025945)]

=== top Cramér’s V / phi ===
[(12, 22, 0.060518978719261304, -0.060518978719261304), (21, 33,0.05849367700259084, -0.05849367700259084), (8, 39, 0.05785027147713257, -0.05785027147713257), (18, 27, 0.05730895511690023, -0.05730895511690023), (3, 39, 0.05684094968280654, -0.05684094968280654), (4, 30, 0.056285054725069165, -0.056285054725069165), (9, 39, 0.0558380478393015, -0.0558380478393015), (2, 26, 0.05569647257770279, -0.05569647257770279), (32, 34, 0.05536784762625872, -0.05536784762625872), (24, 37, 0.055313703804689425, -0.055313703804689425), (10, 11, 0.054847191345503234, -0.054847191345503234),(14, 18, 0.05482289198664016, -0.05482289198664016), (1, 36, 0.054020522357215765, -0.054020522357215765), (1, 27, 0.05342993716899553, -0.05342993716899553), (6, 24, 0.05331070285036815, -0.05331070285036815)]

=== top |log odds ratio| ===
[(12, 22, 0.6364409623582495, 0.4518636188478267), (18, 27, 0.6451468016289824, 0.4382773886584054), (4, 30, 0.6490072586067317, 0.4323113780467053), (21, 33, 0.6499444564120109, 0.4308683714174859), (1, 36, 0.6579630334440669, 0.41860652941117515), (3, 39, 0.6586933016101106, 0.41749725249284203), (1, 27, 0.6620174941319228, 0.41246329721314196), (14, 18, 0.662482683346627, 0.4117608598080863), (8, 39, 0.6655709359952552, 0.4071100563010334), (9, 39, 0.6662543116723488, 0.40608383196977915), (2, 26, 0.666906859679242, 0.40510488347798473), (24, 37, 0.6705415123407572, 0.39966966566272516), (10, 11, 0.6736403640783524, 0.3950588949301573), (32, 34, 0.6746086624003239, 0.3936225156420044), (6, 24, 0.6747108071278369, 0.3934711137983123)]

=== McNemar carry (t→t+1) top ===
[(20, 647.0, 647.0, 0.0007727975270479134), (1, 654.0, 654.0, 0.0007645259938837921), (36, 658.0, 658.0, 0.0007598784194528875), (27, 662.0, 662.0, 0.0007552870090634441), (4, 663.0, 663.0, 0.0007541478129713424), (25, 675.0, 675.0, 0.0007407407407407407), (21, 680.0, 680.0, 0.0007352941176470588), (6, 681.0, 681.0, 0.0007342143906020558), (35, 682.0, 682.0, 0.0007331378299120235), (2, 684.0, 684.0, 0.0007309941520467836)]

=== permutation check (top χ², n_perm=39) ===
[(12, 22, 17.02351745771373, 0.0), (21, 33, 15.903179638669346, 0.0), (8, 39, 15.555247373577467, 0.0), (18, 27, 15.265502332474425, 0.0), (3, 39, 15.017193270799867, 0.0)]

=== pravilo → next (grupa 5) ===
rule: {'last_draw': [3, 7, 12, 13, 18, 24, 29], 'target_sum': 140.43}
next: [6, 8, 11, 22, 25, 33, 39]
"""
