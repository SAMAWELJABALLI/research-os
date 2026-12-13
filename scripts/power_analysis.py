"""Puissance de l'étude : plus petite différence de précision détectable.

Test de McNemar pour deux langues évaluées sur les mêmes items. La puissance est
calculée par l'approximation normale de Connor (1987) :

    puissance = Phi( (delta*sqrt(n) - z_alpha*sqrt(pi)) / sqrt(pi - delta^2) )

où `delta` est l'écart de précision, `n` le nombre d'items appariés et `pi` le taux
de discordance (proportion d'items où les deux langues ne s'accordent pas). Le test
exact n'a pas de forme fermée pour la puissance ; l'approximation est fiable pour
n >= 100, ce qui est le cas ici.

Usage : python3 scripts/power_analysis.py
"""
from __future__ import annotations

import math

Z_80 = 0.8416212335729143


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def power(delta: float, n: int, p_disc: float, z_alpha: float) -> float:
    """Puissance approximée du test de McNemar pour un écart `delta` de précision."""
    if delta <= 0:
        return 0.0
    num = delta * math.sqrt(n) - z_alpha * math.sqrt(p_disc)
    den = math.sqrt(max(p_disc - delta ** 2, 1e-12))
    return phi(num / den)


def min_delta(n: int, p_disc: float, z_alpha: float, target: float = 0.80) -> float:
    lo, hi = 1e-4, min(p_disc, 0.95)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if power(mid, n, p_disc, z_alpha) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    z05 = 1.959963984540054      # alpha = 0.05 bilatéral
    z_holm = 2.807033768343804   # alpha = 0.05 / 10 comparaisons
    print("Plus petite différence de précision détectable (80 % de puissance)\n")
    print(f"{'n items':>8} {'discordance':>12} {'alpha=.05':>10} {'Holm/10':>10}")
    for n in (171, 380, 855):
        for p_disc in (0.10, 0.20, 0.30, 0.40):
            d1 = min_delta(n, p_disc, z05)
            d2 = min_delta(n, p_disc, z_holm)
            print(f"{n:>8} {p_disc:>12.0%} {d1:>9.1%} {d2:>9.1%}")


if __name__ == "__main__":
    main()
