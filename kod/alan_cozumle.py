"""Alan denemesinin tabloları ve grafiği: arama alanı küçüldükçe gereken yol ne kadar kısalıyor?

    python kod/alan_cozumle.py sonuclar/alan.csv --iki-kat sonuclar/alan_hata2.csv --grafik sonuclar/alan.png

Doğru: yolun sonundaki yer 500 m içinde. Gereken yol: alan gerçek yeri içerdiğinde denemelerin %90'ının doğru bulunduğu
en kısa yol; ölçülen uzunluklar arasında log ölçekte ara değer alınır, aralık denemeleri yeniden örnekleyerek bulunur.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DOGRU_M, DUZEY = 500, 0.90
ARAZI = {"deniz": "Deniz (Mare Nectaris)", "yayla": "Yayla"}
GOK = {"yildiz": "Yıldız kamerası", "dunya_gunes": "Dünya + Güneş", "dunya": "Yalnız Dünya", "kare_300": "Gözlem yok (300 km kare)"}
KARE = ["kare_10", "kare_30", "kare_100", "kare_300"]


def tekduze(p):
    """Artmayan yerleri ortalayarak azalmayan eğriye çevirir (havuzlanmış komşular)."""
    b = []
    for x in p:
        b.append([x, 1])
        while len(b) > 1 and b[-2][0] > b[-1][0]:
            v, n = b.pop()
            b[-1] = [(b[-1][0] * b[-1][1] + v * n) / (b[-1][1] + n), b[-1][1] + n]
    return np.concatenate([[v] * n for v, n in b])


def gereken(p, L, duzey=DUZEY):
    p = tekduze(p)
    if p[-1] < duzey:
        return np.inf
    i = int(np.argmax(p >= duzey))
    if i == 0:
        return L[0]
    k = (duzey - p[i - 1]) / (p[i] - p[i - 1])
    return float(np.exp(np.log(L[i - 1]) + k * np.log(L[i] / L[i - 1])))


def ozet(yol, tekrar=1000):
    t = yol.copy() if isinstance(yol, pd.DataFrame) else pd.read_csv(yol)
    t["dogru"] = t.hata_m < DOGRU_M
    rng, r = np.random.default_rng(3), []
    for (ar, al), g in t.groupby(["arazi", "alan"]):
        P = g.pivot(index="tohum", columns="uzunluk_km", values="dogru").astype(float)
        ic = g.drop_duplicates("tohum").set_index("tohum").icinde.astype(bool).loc[P.index].values
        L, Q = P.columns.values.astype(float), P.values[ic]
        b = np.array([gereken(Q[rng.integers(len(Q), size=len(Q))].mean(0), L) for _ in range(tekrar)])
        kac = (~g.dogru & g.icinde & (g.gercek_maliyet < g.maliyet - .01)).groupby(g.uzunluk_km).mean().max()
        r.append(dict(arazi=ar, alan=al, n=len(P), icinde=100 * ic.mean(), alan_km2=g.alan_km2.median(),
                      gok_km=g.gok_hatasi_km.median() if "gok_hatasi_km" in g else np.nan, L=L, p_ic=100 * Q.mean(0),
                      p_hep=100 * P.values.mean(0), yol=gereken(Q.mean(0), L), alt=np.quantile(b, .025, method="nearest"), ust=np.quantile(b, .975, method="nearest"),
                      yol50=gereken(Q.mean(0), L, .5), hata_m=g.hata_m[g.dogru & (g.uzunluk_km >= 5)].median(), kacan=100 * kac))
    return pd.DataFrame(r)


def farklar(yol, tekrar=1000):
    """Aynı denemelerde (bütün alanlar gerçek yeri içerirken) iki alanın gereken yolları arasındaki fark, km."""
    t = pd.read_csv(yol)
    t["dogru"] = (t.hata_m < DOGRU_M).astype(float)
    rng = np.random.default_rng(4)
    for ar, g in t.groupby("arazi"):
        ic = g.groupby("tohum").icinde.all()
        g = g[g.tohum.isin(ic[ic].index)]
        P = {al: x.pivot(index="tohum", columns="uzunluk_km", values="dogru") for al, x in g.groupby("alan")}
        L = P["dunya"].columns.values.astype(float)
        for a, b, ad in (("kare_300", "dunya", "gözlem yok - yalnız Dünya"), ("dunya", "yildiz", "yalnız Dünya - yıldız"),
                         ("dunya", "dunya_gunes", "yalnız Dünya - Dünya + Güneş")):
            for duzey in (.5, DUZEY):
                f = lambda i: gereken(P[a].values[i].mean(0), L, duzey) - gereken(P[b].values[i].mean(0), L, duzey)
                n = len(P[a])
                d0 = f(np.arange(n))
                if not np.isfinite(d0):
                    continue
                d = np.array([f(rng.integers(n, size=n)) for _ in range(tekrar)])
                d = d[np.isfinite(d)]
                print(f"    {ar:6} {ad:30} %{100 * duzey:.0f} yolu farkı {d0:.2f} km ({np.quantile(d, .025):.2f} - {np.quantile(d, .975):.2f}), n={n}")


def km(x):
    return ">20" if not np.isfinite(x) else f"{x:.1f}"


def tablo(ad, o):
    print(f"\n{ad}")
    sira = [k for k in ["yildiz", "dunya_gunes", "dunya"] + KARE]
    for ar in ARAZI:
        g = o[o.arazi == ar].set_index("alan").loc[sira]
        L = g.L.iloc[0]
        print(f"  {ar} (n={g.n.iloc[0]})")
        print(f"    {'alan':12}{'km²':>8}{'gök hatası km':>15}{'içerme %':>10}{'%50 yolu km':>13}{'%90 yolu km':>20}{'en çok kaçan %':>16}   "
              "doğru % (bütün denemeler): " + " ".join(f"{x:g}" for x in L))
        for al, x in g.iterrows():
            gk = "-" if np.isnan(x.gok_km) else f"{x.gok_km:.1f}"
            print(f"    {al:12}{x.alan_km2:8.0f}{gk:>15}{x.icinde:10.1f}{km(x.yol50):>13}{f'{km(x.yol)} ({km(x.alt)}-{km(x.ust)})':>20}{x.kacan:16.1f}   "
                  + " ".join(f"{v:.0f}" for v in x.p_hep))
        k = g.loc[KARE]
        s = np.isfinite(k.yol.astype(float))
        if s.sum() >= 2:
            egim, sabit = np.polyfit(np.log10(k.alan_km2[s].astype(float)), k.yol[s].astype(float), 1)
            print(f"    kareler: alan 10 kat büyüyünce %90 yolu {egim:.2f} km uzuyor; aynı alanda şeridin sapması "
                  + ", ".join(f"{al} {g.yol[al] - (sabit + egim * np.log10(g.alan_km2[al])):+.2f} km" for al in ("yildiz", "dunya_gunes", "dunya")))


def ciz(ozetler, yol):
    ink, ikincil, izgara = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": ink, "axes.edgecolor": izgara,
                         "xtick.color": ikincil, "ytick.color": ikincil, "axes.labelcolor": ikincil})
    fig, eks = plt.subplots(2, 2, figsize=(9, 7.6), sharey="row", layout="constrained")
    o = ozetler[0][1]
    renk = dict(zip(GOK, ("#257de0", "#f47230", "#00b894", "#f2a600")))
    im = dict(zip(GOK, "osD^"))
    for ax, (ar, ar_ad) in zip(eks[0], ARAZI.items()):
        for al, et in GOK.items():
            x = o[(o.arazi == ar) & (o.alan == al)].iloc[0]
            ax.plot(x.L, x.p_ic, color=renk[al], lw=2, marker=im[al], ms=8, mec="white", mew=1.5, label=et)
        ax.axhline(100 * DUZEY, color=ikincil, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.set_xscale("log")
        ax.set_xticks([.5, 1, 2, 5, 10, 20], ["0,5", "1", "2", "5", "10", "20"])
        ax.minorticks_off()
        ax.set_ylim(-3, 103)
        ax.set_title(ar_ad, loc="left", fontsize=10.5, color=ink)
        ax.set_xlabel("Yol uzunluğu (km)")
    eks[0][0].set_ylabel("Doğru bulunan (%), alan gerçek yeri içerdiğinde")
    eks[0][1].legend(frameon=False, loc="lower right", labelcolor=ink)
    eks[0][0].text(.52, 100 * DUZEY + 1.5, "%90", color=ikincil, fontsize=9)
    kisa = dict(yildiz="Yıldız", dunya_gunes="Dünya +\nGüneş", dunya="Yalnız\nDünya")
    for ax, ar in zip(eks[1], ARAZI):
        for (ad, oz), r in zip(ozetler, ("#257de0", "#f47230")):
            g = oz[oz.arazi == ar].set_index("alan")
            g = g[np.isfinite(g.yol.astype(float))]
            if g.empty:
                ax.text(.98, .03, f"{ad}: 20 km'de de %90'a ulaşılmıyor", transform=ax.transAxes, ha="right", color=ikincil, fontsize=9)
                continue
            k, sk = g.loc[[x for x in KARE if x in g.index]], g.loc[[x for x in kisa if x in g.index]]
            ax.plot(k.alan_km2, k.yol, color=r, lw=2, marker="s", ms=8, mec="white", mew=1.5, label=f"Kare alan, {ad}")
            ax.errorbar(sk.alan_km2, sk.yol, yerr=[sk.yol - sk.alt, np.where(np.isfinite(sk.ust), sk.ust, 20) - sk.yol], fmt="o", ms=9,
                        color=r, mec="white", mew=1.5, elinewidth=1.2, label=f"Gök gözlemi, {ad}", zorder=4)
            if ad == ozetler[0][0]:
                for al, et in kisa.items():
                    ust = al == "yildiz"                         # soldaki iki nokta yan yana: biri üstten, biri alttan yazılır
                    ax.annotate(et, (sk.alan_km2[al], (sk.ust if ust else sk.alt)[al]), xytext=(0, 7 if ust else -7),
                                textcoords="offset points", ha="center", va="bottom" if ust else "top", fontsize=8.5, color=ikincil)
        ax.set_xscale("log")
        ax.set_xlabel("Arama alanı (km²)")
        ax.set_xticks([100, 1e3, 1e4, 1e5], ["100", "1.000", "10.000", "100.000"])
        ax.minorticks_off()
        ax.set_ylim(0, 8)
    eks[1][0].set_ylabel("%90 başarı için gereken yol (km)")
    eks[1][1].legend(frameon=False, loc="upper left", labelcolor=ink, fontsize=9)
    for ax in eks.flat:
        ax.grid(axis="y", color=izgara, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for k in ("top", "right", "left"):
            ax.spines[k].set_visible(False)
    fig.savefig(yol, dpi=200, facecolor="white")
    print("\nyazıldı:", yol)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--iki-kat", default="")
    p.add_argument("--grafik", default="")
    a = p.parse_args()
    ozetler = [(ad, ozet(y)) for ad, y in (("temel hata", a.csv), ("iki kat hata", a.iki_kat)) if y]
    for ad, o in ozetler:
        tablo(ad, o)
        print("  aynı denemelerde fark (parantezde %95 aralık):")
        farklar(a.csv if ad == "temel hata" else a.iki_kat)
    if a.grafik:
        ciz(ozetler, a.grafik)


if __name__ == "__main__":
    main()
