"""Şerit testinin tablolarını yazar ve grafiğini çizer.

    python kod/serit_cozumle.py sonuclar/iki_asama.csv --iki-kat sonuclar/iki_asama_hata2.csv --grafik sonuclar/iki_asama.png

Doğru: yolun sonundaki yer 500 m içinde. Şeridin gerçek yeri içermediği denemeler de başarısız sayılır.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DOGRU_M = 500
ARAZI = {"deniz": "Deniz (Mare Nectaris)", "yayla": "Yayla"}
YONTEM = {"serit": ("Şerit içinde", "#257de0", "o"), "genis": ("300 × 300 km içinde", "#f47230", "s"),
          "iki_asama": ("Önce şerit, gerekirse geniş", "#00b894", "D")}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    o, y = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return o - y, o + y


def ozet(yol):
    t = pd.read_csv(yol)
    t["dogru"] = t.hata_m < DOGRU_M
    # gerçek yer daha iyi oturduğu halde aday olamamışsa belirsizlik değil, aramanın kusurudur
    t["kacirdi"] = ~t.dogru & (t.gercek_maliyet < t.maliyet - .01) & ((t.yontem == "genis") | t.serit_icinde | (t.get("genisledi", False) == True))
    r = []
    for (ar, yo, uz), g in t.groupby(["arazi", "yontem", "uzunluk_km"]):
        k, n = int(g.dogru.sum()), len(g)
        alt, ust = wilson(k, n)
        h = g.hata_m[g.dogru]
        r.append(dict(arazi=ar, yontem=yo, uzunluk_km=uz, n=n, dogru=100 * k / n, alt=100 * alt, ust=100 * ust, hata_m=h.median(),
                      hata95_m=h.quantile(.95), sure_s=g.sure_s.median(), alan_km2=g.alan_km2.median(), kacirdi=int(g.kacirdi.sum())))
    return t, pd.DataFrame(r)


def tablo(baslik, t, o):
    d = t.drop_duplicates(["arazi", "tohum"])
    print(f"\n{baslik}")
    for ar, g in d.groupby("arazi"):
        print(f"  {ar}: {len(g)} deneme, şerit gerçek yeri %{100 * g.serit_icinde.mean():.1f} içeriyor, "
              f"arazi eşlemeden önce medyan hata {g.dunya_hatasi_km.median():.1f} km, şerit alanı (ortanca) "
              f"{o[(o.arazi == ar) & (o.yontem == 'serit')].alan_km2.iloc[0]:.0f} km²")
    y = [k for k in YONTEM if k in set(o.yontem)]
    ad = dict(serit="şerit", genis="geniş", iki_asama="iki aşama")
    print(f"  {'arazi':7}{'yol km':>7}" + "".join(f"{ad[k] + ' doğru %':>20}" for k in y)
          + f"{'hata m (medyan / %95)':>24}{'medyan süre s':>21}{'kaçan':>9}")
    for (ar, uz), g in o.groupby(["arazi", "uzunluk_km"]):
        g = g.set_index("yontem").loc[y]
        son = g.iloc[-1] if "iki_asama" in y else g.loc["serit"]
        print(f"  {ar:7}{uz:7d}" + "".join(f"{f'{x.dogru:.0f} ({x.alt:.0f}-{x.ust:.0f})':>20}" for x in g.itertuples())
              + f"{f'{son.hata_m:.0f} / {son.hata95_m:.0f}':>24}{' / '.join(f'{v:.1f}' for v in g.sure_s):>21}{'+'.join(map(str, g.kacirdi)):>9}")
    # aynı denemelerde yöntemler arasındaki fark
    p = t.pivot(index=["arazi", "tohum", "uzunluk_km"], columns="yontem", values="dogru").astype(bool)
    for a, b in (("serit", "genis"),) + ((("iki_asama", "serit"), ("iki_asama", "genis")) if "iki_asama" in y else ()):
        f = p.groupby(["arazi", "uzunluk_km"]).apply(lambda x: f"+{(x[a] & ~x[b]).sum()} -{(~x[a] & x[b]).sum()}")
        print(f"  aynı denemede {ad[a]}, {ad[b]} aramasına göre kazandığı ve kaybettiği:")
        print("    " + f.unstack().to_string().replace("\n", "\n    "))
    if "iki_asama" in y:
        i = t[t.yontem == "iki_asama"]
        f = (100 * i.groupby(["arazi", "uzunluk_km"]).genisledi.mean().astype(float)).round(1)
        print("  iki aşamalıda geniş aramanın başlatıldığı denemeler, %:")
        print("    " + f.unstack().to_string().replace("\n", "\n    "))
        print("  iki aşamalıda ortalama süre, s:")
        print("    " + i.groupby(["arazi", "uzunluk_km"]).sure_s.mean().round(2).unstack().to_string().replace("\n", "\n    "))


def ciz(ozetler, yol):
    ink, ikincil, izgara = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": ink, "axes.edgecolor": izgara,
                         "xtick.color": ikincil, "ytick.color": ikincil, "axes.labelcolor": ikincil})
    fig, eks = plt.subplots(len(ozetler), 2, figsize=(8.2, 3.3 * len(ozetler) + .5), sharex=True, sharey=True, squeeze=False,
                            layout="constrained")
    for i, (ad, o) in enumerate(ozetler):
        for ax, (ar, ar_ad) in zip(eks[i], ARAZI.items()):
            var = [(y, v) for y, v in YONTEM.items() if y in set(o.yontem)]
            for j, (y, (et, renk, im)) in enumerate(var):
                g = o[(o.arazi == ar) & (o.yontem == y)].sort_values("uzunluk_km")
                x = np.arange(len(g)) + (j - (len(var) - 1) / 2) * .11
                ax.vlines(x, g.alt, g.ust, color=renk, lw=1.2, alpha=.6)
                ax.plot(x, g.dogru, color=renk, lw=2, marker=im, ms=8, mec="white", mew=1.6, label=et, solid_capstyle="round")
            ax.set_title(f"{ar_ad}, {ad}", loc="left", fontsize=10.5, color=ink)
            ax.set_xticks(range(len(g)), [str(k) for k in g.uzunluk_km])
            ax.set_ylim(-3, 103)
            ax.set_yticks(range(0, 101, 25))
            ax.grid(axis="y", color=izgara, lw=1)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for k in ("top", "right", "left"):
                ax.spines[k].set_visible(False)
        eks[i][0].set_ylabel("Doğru bulunan (%)")
    for ax in eks[-1]:
        ax.set_xlabel("Yol uzunluğu (km)")
    eks[0][0].legend(frameon=False, loc="lower right", labelcolor=ink)
    fig.savefig(yol, dpi=200, facecolor="white")
    print("\nyazıldı:", yol)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--iki-kat", default="", help="hataların iki katıyla yapılan denemenin dosyası")
    p.add_argument("--grafik", default="")
    a = p.parse_args()
    ozetler = []
    for ad, yol in (("temel hata", a.csv), ("iki kat hata", a.iki_kat)):
        if yol:
            t, o = ozet(yol)
            tablo(f"{ad} ({yol})", t, o)
            ozetler.append((ad, o))
    if a.grafik:
        ciz(ozetler, a.grafik)


if __name__ == "__main__":
    main()
