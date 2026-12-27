"""Sonuç dosyasından özet tabloları yazar ve grafiği çizer.

Örnek:
    python kod/cozumle.py sonuclar/ilk_deneme.csv --grafik sonuclar/grafik.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KM_DER = 1737.4 * np.pi / 180    # Ay yüzeyinde 1 derece = 30,3 km
EVRELER = ["3-25", "25-60", "60-85", "85-95", "95-100"]


def oku(yol):
    d = pd.read_csv(yol)
    d["hata_km"] = np.hypot(d.hata_dunya_yonu_km, d.hata_yan_km)
    d["evre"] = pd.cut(d.dunya_aydinligi, [0, .25, .6, .85, .95, 1.01], labels=EVRELER)
    return d


def toplam_hata(s, sigma, rng, gunes=False, tekrar=200):
    """Görüntü hatasına eksen başına sigma derecelik eğimölçer hatası ekler.

    gunes=True: dönme görüntüden değil, 0,1 derece hatalı bir Güneş sensöründen alınır.
    """
    r = np.repeat(s.hata_dunya_yonu_km.values, tekrar)
    t = np.repeat(s.hata_yan_km.values, tekrar)
    if gunes:
        aci = np.repeat(s.gunes_dunya_acisi.values, tekrar)
        el = np.repeat(s.dunya_yuksekligi.values, tekrar)
        t = KM_DER * np.cos(np.radians(el)) * rng.normal(0, 0.1, len(t)) / np.sin(np.radians(aci))
    r = r + KM_DER * rng.normal(0, sigma, len(r))
    t = t + KM_DER * rng.normal(0, sigma, len(t))
    return np.hypot(r, t), r, t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--sigma", type=float, default=0.05, help="eğimölçer hatası (derece, eksen başına)")
    p.add_argument("--grafik", default="")
    a = p.parse_args()
    d, rng = oku(a.csv), np.random.default_rng(5)
    q = lambda x, k: np.quantile(np.abs(x), k)

    print(f"\nEğimölçer hatası {a.sigma} derece; dolun Dünya (aydınlık >= %95) hariç. Birim km.")
    print(f"{'kamera':8}{'n':>5}{'medyan':>9}{'%95':>9}{'dar eksen %95':>16}{'uzun eksen %95':>16}")
    for k, s in d[d.dunya_aydinligi < .95].groupby("kamera"):
        e, r, t = toplam_hata(s, a.sigma, rng)
        print(f"{k:8}{len(s):5d}{q(e, .5):9.1f}{q(e, .95):9.1f}{q(r, .95):16.1f}{q(t, .95):16.1f}")

    print("\nAynı durumlarda Dünya tek başına / Dünya + Güneş (Güneş ufuktan 5 derece yukarıda):")
    s = d[(d.dunya_aydinligi < .95) & (d.gunes_yuksekligi > 5) & d.gunes_dunya_acisi.between(15, 165)]
    for k, g in s.groupby("kamera"):
        e1, e2 = toplam_hata(g, a.sigma, rng)[0], toplam_hata(g, a.sigma, rng, gunes=True)[0]
        print(f"{k:8} n={len(g):4d}  medyan {q(e1, .5):6.1f} -> {q(e2, .5):5.1f} km")

    print("\nEvreye göre (yalnızca görüntü hatası, km):")
    B = []
    for (k, ev), g in d.groupby(["kamera", "evre"], observed=True):
        m = np.median(rng.choice(g.hata_km.values, (4000, len(g))), axis=1)
        B.append(dict(kamera=k, evre=ev, n=len(g), medyan=g.hata_km.median(), alt=np.quantile(m, .025),
                      ust=np.quantile(m, .975), donme_10der_ustu=int((g.donme_hatasi_der.abs() > 10).sum())))
    B = pd.DataFrame(B)
    print(B.round(1).to_string(index=False))

    if not a.grafik:
        return
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    stil = {"genis": ("30 px", "#B5651D", "s"), "orta": ("90 px", "#2A6FBB", "o"), "dar": ("390 px", "#1B1B1B", "^")}
    for j, k in enumerate([k for k in stil if k in set(B.kamera)]):
        b = B[B.kamera == k]
        x = np.array([EVRELER.index(e) for e in b.evre]) + (j - 1) * .17
        ax.errorbar(x, b.medyan, yerr=[b.medyan - b.alt, b.ust - b.medyan], fmt=stil[k][2], ms=7, color=stil[k][1],
                    lw=1.4, label=stil[k][0])
    ax.set_yscale("log")
    ax.set_xticks(range(5), EVRELER)
    ax.set_xlabel("Dünya diskinin aydınlık kısmı (%)")
    ax.set_ylabel("Medyan konum hatası (km)")
    ax.grid(axis="y", color="#DDDDDD", lw=.6)
    ax.legend(title="Görüntüde Dünya'nın çapı", frameon=False)
    fig.savefig(a.grafik, dpi=200)
    print("\nyazıldı:", a.grafik)


if __name__ == "__main__":
    main()
