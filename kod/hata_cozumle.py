"""Araç hatalarının ayrı ayrı etkisi: tablo ve grafik (hata_denemesi.py çıktıları).

    python kod/hata_cozumle.py --grafik sonuclar/hata_etkisi.png

Kat 1 uctan_uca.csv'den, yapay arazide serit.csv'den gelir. Farklar aynı yolun iki sonucu arasındadır; aralıklar yer yer örneklenir (nac_cozumle.aralik).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nac_cozumle import aralik, oku

HATA = {"yol": ("Alınan yol", "%2", "#257de0", "o"), "yon": ("Yön", "0,2°", "#f4702e", "s"),
        "egim": ("Sürerken eğim", "0,05°", "#00b894", "D"), "gok": ("Dünya'ya bakarken eğim", "0,05°", "#f0a500", "^")}
EK = {"tekerlek": ("Kamerasız araç: yol %10, yön 0,5°, sürerken eğim 0,1°", "temel değerler"), "harita": ("Harita", "2,9 m"), "hepsi": ("Hepsi birlikte", "temel değerler")}
DOSYA = {"serit": "sonuclar/hata_serit.csv", "bilinen": "sonuclar/hata_serit_bilinen.csv", "iki_asama": "sonuclar/hata_iki_asama.csv"}
AD = {"serit": "Şerit içinde arama, arama hatanın büyüdüğünü bilmiyor", "bilinen": "Şerit içinde arama, araç hatasının büyüklüğünü biliyor",
      "iki_asama": "İki aşamalı arama, arama hatanın büyüdüğünü bilmiyor"}


def topla():
    u = oku(["sonuclar/uctan_uca.csv"])
    cikti = {}
    for k, d in DOSYA.items():
        if not Path(d).exists():
            continue
        t = oku([d])
        yo = "iki_asama" if k == "iki_asama" else "serit"
        t = t[t.yontem == yo]
        t = pd.concat([t] + [u[(u.yontem == yo) & u.yer.isin(t.yer)].assign(hata=h, kat=1.0) for h in t.hata.unique()], ignore_index=True)
        assert t.groupby(["hata", "kat", "uzunluk_km"]).size().nunique() == 1, d
        cikti[k] = t
    return cikti


def yaz(c):
    for k, t in c.items():
        print(f"\n{AD[k]}. Doğru bulunan, %; ayraçta kat 1'den fark, puan ve %95 aralığı")
        for h in [q for q in {**HATA, **EK} if q in set(t.hata)]:
            print(f"  {({**HATA, **EK})[h][0]} (kat 1: {({**HATA, **EK})[h][1]})")
            taban = t[(t.hata == h) & (t.kat == 1)].set_index(["yer", "tohum", "uzunluk_km"]).dogru.astype(float)
            for kat, g in t[t.hata == h].groupby("kat"):
                s = f"    {kat:g} kat "
                for uz, v in g.groupby("uzunluk_km"):
                    v = v.set_index(["yer", "tohum", "uzunluk_km"])
                    f = (100 * (v.dogru - taban.loc[v.index])).rename("f").reset_index()
                    a = aralik(f, "f")
                    s += f" | {uz:2d} km {100 * v.dogru.mean():5.1f} ({f.f.mean():+5.1f}; {a[0]:+.0f}, {a[1]:+.0f})"
                b = g[g.uzunluk_km == 5]
                kacan = 100 * (~b.dogru & b.serit_icinde & (b.gercek_maliyet < b.maliyet)).mean()       # doğru yer daha iyi oturuyor, kaba arama bulamamış
                print(s + f" | 5 km: hata {b.hata_m[b.dogru].median():.0f} m, kaçan %{kacan:.0f}" + (f" | geniş arama 5 km %{100 * g[g.uzunluk_km == 5].genisledi.astype(float).mean():.0f}" if k == "iki_asama" else ""))


def benzetim():
    """Yapay arazide iki kat hata, şerit içinde. "hepsi" önceki iki kat hata denemesidir (serit_hata2.csv)."""
    u, t = oku(["sonuclar/serit.csv"]), oku(["sonuclar/hata_benzetim.csv"]).rename(columns=dict(yer="arazi"))
    t = pd.concat([u[u.yontem == "serit"].assign(hata="temel")[["arazi", "hata", "uzunluk_km", "dogru"]], t[["arazi", "hata", "uzunluk_km", "dogru"]]])
    print("\nYapay arazi, şerit içinde, her seferinde bir hata 2 kat. Doğru bulunan, % (arazi başına 200 yol)")
    print((100 * t.pivot_table(index=["arazi", "hata"], columns="uzunluk_km", values="dogru")).round(0).astype(int)
          .reindex(["temel", "yon", "egim", "yol", "harita", "hepsi"], level=1).to_string())


def ciz(c, yol):
    ink, ikincil, izgara = "#1f1f1f", "#5f5f5f", "#e6e6e6"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": ink, "axes.edgecolor": izgara, "xtick.color": ikincil,
                         "ytick.color": ikincil, "axes.labelcolor": ikincil})
    f, ax = plt.subplots(1, 3, figsize=(10, 4.3), sharey=True, layout="constrained")
    t = c["serit"]
    for x, uz in zip(ax, (2, 5, 10)):
        for h, (ad, _, renk, im) in HATA.items():
            o = 100 * t[(t.hata == h) & (t.uzunluk_km == uz)].groupby("kat").dogru.mean()
            x.plot(o.index, o, color=renk, lw=2, marker=im, ms=7.5, mec="white", mew=1.4, label=ad)
        x.axvline(1, color="#b5b5b5", lw=1, ls=(0, (4, 3)), zorder=0)
        x.set_title(f"{uz} km yol", loc="left", fontsize=10.5, color=ink)
        x.set(xlabel="Hatanın katı (1: varsayılan)", ylim=(48, 102), xticks=sorted(t.kat.unique()))
        x.grid(axis="y", color=izgara, lw=1)
        x.set_axisbelow(True)
        x.spines[["top", "right", "left"]].set_visible(False)
        x.tick_params(length=0)
    ax[0].set_ylabel("Doğru bulunan (%), şerit içinde")
    f.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="outside upper left", ncols=4, labelcolor=ink)
    f.savefig(yol, dpi=200, facecolor="white")
    print("yazıldı:", yol)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grafik", default="")
    a = p.parse_args()
    c = topla()
    yaz(c)
    benzetim()
    if a.grafik:
        ciz(c, a.grafik)
