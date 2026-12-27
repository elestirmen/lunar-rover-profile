"""Yerçekimi sapmasının uçtan uca denemeye etkisi: tablo ve grafik. Aynı yollar üç kez aranmıştır:

    sapma yok     uctan_uca*.csv (kusursuz düzeltmeye eşdeğer)
    düzeltmesiz   sapma var, araç bilmiyor
    düzeltmeli    sapma var, araç GRAIL ile düzeltiyor, kısa dalgalar kalıyor

    python kod/cekim_cozumle.py --grafik sonuclar/cekim_sapmasi.png

Farklar aynı yolun iki sonucu arasındadır; aralıklar yer yer örneklenir (nac_cozumle.aralik).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from nac_cozumle import aralik, oku

DURUM = {"yok": ("Sapma yok", "#8a8a8a", "s"), "duzeltmesiz": ("Sapma var, düzeltilmedi", "#f4702e", "^"),
         "duzeltmeli": ("Sapma var, GRAIL ile düzeltildi", "#257de0", "o")}
YONTEM = {"serit": "Şerit", "iki_asama": "İki aşama"}
ANAHTAR = ["yer", "tohum", "uzunluk_km"]


def topla():
    t = pd.concat([oku(["sonuclar/uctan_uca.csv", "sonuclar/uctan_uca_20km.csv"]).assign(cekim="yok"),
                   oku(["sonuclar/cekim_uctan_uca.csv", "sonuclar/cekim_uctan_uca_20km.csv"])], ignore_index=True)
    t = t[t.yontem.isin(YONTEM)]
    n = t.groupby(["yontem", "cekim", "uzunluk_km"]).size().unstack(1)
    assert (n.nunique(axis=1) == 1).all(), "yol sayıları eşit değil"
    return t


def yaz(t):
    d = t[t.yontem == "serit"].drop_duplicates(["cekim", "yer", "tohum"])
    print("Yol almadan önce (440 yol):")
    for c, (ad, *_) in DURUM.items():
        g = d[d.cekim == c]
        a = aralik(g, "serit_icinde")
        print(f"  {ad:34} şerit gerçek yeri içeriyor %{100 * g.serit_icinde.mean():.1f} ({100 * a[0]:.1f}-{100 * a[1]:.1f}), gök hatası ortanca {g.dunya_hatasi_km.median():.1f} km")
    print("\nDoğru bulunan yol (500 m içinde), yanında aynı yollarda 'sapma yok'tan fark, puan (%95 aralık)")
    for yo, ad in YONTEM.items():
        print(ad)
        for uz, g in t[t.yontem == yo].groupby("uzunluk_km"):
            p = g.pivot(index=["yer", "tohum"], columns="cekim", values="dogru").astype(float).reset_index()
            s = f"  {uz:3d} km  n={len(p):3d}  yok {int(p.yok.sum()):3d}"
            for c in ("duzeltmesiz", "duzeltmeli"):
                p["f"] = 100 * (p[c] - p.yok)
                a = aralik(p, "f")
                s += f" | {c} {int(p[c].sum()):3d}, {p.f.mean():+5.1f} ({a[0]:+.1f}, {a[1]:+.1f})"
            print(s)
    print("\nYer yer: şeridin gerçek yeri içerdiği yol (%) ve 2 km'de iki aşamanın bulduğu (30 yolda); yerler kaymaya göre sıralı")
    k = pd.read_csv("sonuclar/cekim_sapmasi.csv").drop_duplicates("yer").set_index("yer").kayma_ortanca_km
    g = t[(t.yontem == "iki_asama") & (t.uzunluk_km == 2)]
    u = pd.concat({"şerit içinde %": 100 * d.assign(v=d.serit_icinde.astype(float)).pivot_table(index="yer", columns="cekim", values="v")[list(DURUM)],
                   "2 km": g.pivot_table(index="yer", columns="cekim", values="dogru", aggfunc="sum")[list(DURUM)]}, axis=1).round(0).astype(int)
    u["kayma_km"] = k.round(2)
    print(u.sort_values("kayma_km").to_string())
    print("\nDoğru bulununca ortanca hata, m / geniş arama başlayan yol, %")
    g = t[t.yontem == "iki_asama"]
    print(pd.concat({"hata": g[g.dogru].pivot_table(index="uzunluk_km", columns="cekim", values="hata_m", aggfunc="median"),
                     "geniş": 100 * g.assign(b=g.genisledi.astype(float)).pivot_table(index="uzunluk_km", columns="cekim", values="b")}, axis=1).round(0).to_string())


def ciz(t, yol):
    import serit as s
    from cekim import KLASOR, PPD
    ink, ikincil, izgara = "#1f1f1f", "#5f5f5f", "#e6e6e6"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": ink, "axes.edgecolor": izgara, "xtick.color": ikincil,
                         "ytick.color": ikincil, "axes.labelcolor": ikincil})
    f = plt.figure(figsize=(9, 8.6), layout="constrained")
    ax = f.subplot_mosaic("AA;BC", height_ratios=[1.45, 1])
    a = np.load(KLASOR / "karo_sapma.npy", mmap_mode="r")[0]
    x, y = (np.array(q[::4, ::4]) * s.RM / 1e3 for q in a[:2])
    renk = LinearSegmentedColormap.from_list("mavi", ["#f3f8fe", "#a9cdf6", "#257de0", "#0b3c78"])
    r = ax["A"].imshow(np.hypot(x, y), extent=(0, 45, -30, 0), cmap=renk, vmin=0, vmax=4, aspect="equal", interpolation="bilinear")
    k = 32
    i, j = np.meshgrid(np.arange(k // 2, x.shape[0], k), np.arange(k // 2, x.shape[1], k), indexing="ij")
    ax["A"].quiver((j + .5) * 4 / PPD, -(i + .5) * 4 / PPD, y[i, j], x[i, j], color=ink, width=.0013, scale=60, alpha=.75)
    c = pd.read_csv("sonuclar/uctan_uca.csv").groupby("yer")[["enlem", "boylam"]].median()
    ax["A"].scatter(c.boylam, c.enlem, s=46, color="white", ec=ink, lw=1.6, zorder=3)
    ax["A"].set(xlabel="Doğu boylamı (derece)", ylabel="Enlem (derece)", yticks=range(-30, 1, 10))
    ax["A"].set_title("Düzeltilmezse konum ne kadar kayar (oklar kayma yönü, noktalar on yer)", loc="left", fontsize=10.5, color=ink)
    cb = f.colorbar(r, ax=ax["A"], shrink=.8, pad=.015, extend="max", ticks=range(5))
    cb.set_label("km")
    cb.outline.set_visible(False)
    for h, yo in zip("BC", YONTEM):
        for q, (c, (et, rk, im)) in enumerate(DURUM.items()):
            g = t[(t.yontem == yo) & (t.cekim == c)]
            o = pd.DataFrame([dict(uz=uz, o=100 * v.dogru.mean(), a=aralik(v, "dogru")) for uz, v in g.groupby("uzunluk_km")])
            X = np.arange(len(o)) + (q - 1) * .13
            ax[h].vlines(X, [100 * v[0] for v in o.a], [100 * v[1] for v in o.a], color=rk, lw=1.2, alpha=.6)
            ax[h].plot(X[:4], o.o[:4], color=rk, lw=2)
            ax[h].plot(X, o.o, color=rk, lw=0, marker=im, ms=8, mec="white", mew=1.4, label=et)
        ax[h].set_xticks(range(len(o)), [str(v) for v in o.uz])
        ax[h].set(ylim=(-2, 104), xlabel="Yol uzunluğu (km)")
        ax[h].set_title(YONTEM[yo] + (": doğru bulunan (%)" if h == "B" else ""), loc="left", fontsize=10.5, color=ink)
        ax[h].grid(axis="y", color=izgara, lw=1)
        ax[h].set_axisbelow(True)
        ax[h].spines[["top", "right", "left"]].set_visible(False)
        ax[h].tick_params(length=0)
    ax["C"].legend(frameon=False, loc="lower right", labelcolor=ink, fontsize=9.5)
    f.savefig(yol, dpi=200, facecolor="white")
    print("yazıldı:", yol)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grafik", default="")
    a = p.parse_args()
    t = topla()
    yaz(t)
    if a.grafik:
        ciz(t, a.grafik)
