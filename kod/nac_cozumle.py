"""Gerçek arazi sınamasının tablolarını yazar ve grafiğini çizer.

    python kod/nac_cozumle.py sonuclar/nac_sinama.csv sonuclar/nac_sinama_20km.csv --grafik sonuclar/nac_sinama.png

    python kod/nac_cozumle.py sonuclar/nac_sinama.csv sonuclar/nac_sinama_20km.csv --uctan-uca sonuclar/uctan_uca.csv sonuclar/uctan_uca_20km.csv --grafik sonuclar/uctan_uca.png

İkincisi, Dünya görüntüsünün hatası da gerçek uydu görüntülerinden gelen denemeyi (uçtan uca gerçek veri) yalnız arazisi
gerçek olanla yan yana koyar; yollar ayrı olduğu için eşlenmiş fark verilmez.

Doğru: yolun sonundaki yer 500 m içinde. Aynı yerdeki yollar birbirine benzediği için aralıklar yer yer örneklenir
(önce yerler, sonra o yerdeki yollar yeniden çekilir). Denizde yalnız iki yer olduğundan oradaki aralık yol yol
hesaplanır (Wilson) ve başka denizlere genellenemez.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from serit_cozumle import DOGRU_M, wilson

YONTEM = {"serit": "Şerit", "genis": "Geniş alan (300 × 300 km)", "iki_asama": "İki aşama"}
KAYNAK = {"nac": ("Gerçek profil (NAC)", "#257de0", "o"), "yapay": ("Benzetim (yapay harita hatası)", "#8a8a8a", "s")}
UCTAN = {"uctan": ("Uçtan uca gerçek veri", "#257de0", "o"), "nac": ("Arazi gerçek, bulutlar yapay", "#8a8a8a", "s")}
TUR = {"deniz": "Deniz", "yayla": "Yayla"}


def aralik(t, deger, n=4000, tohum=1):
    """Yerleri, sonra yer içindeki yolları yeniden örnekleyerek ortalamanın %95 aralığı."""
    rng = np.random.default_rng(tohum)
    g = [x[deger].to_numpy(float) for _, x in t.groupby("yer")]
    w = np.array([len(v) for v in g], float)
    s = rng.integers(len(g), size=(n, len(g)))
    pay = np.empty(s.shape)
    for i, v in enumerate(g):
        m = s == i
        pay[m] = v[rng.integers(len(v), size=(m.sum(), len(v)))].mean(1)
    return np.quantile((pay * w[s]).sum(1) / w[s].sum(1), (.025, .975))


def oku(yollar):
    t = pd.concat([pd.read_csv(y) for y in yollar], ignore_index=True)
    t["dogru"] = t.hata_m < DOGRU_M
    return t


def oranlar(t):
    r = []
    for (tur, ka, yo, uz), g in t.groupby(["tur", "kaynak", "yontem", "uzunluk_km"]):
        k, n = int(g.dogru.sum()), len(g)
        a = wilson(k, n) if g.yer.nunique() < 3 else aralik(g, "dogru")
        r.append(dict(tur=tur, kaynak=ka, yontem=yo, uzunluk_km=uz, yer=g.yer.nunique(), n=n, dogru=100 * k / n, alt=100 * max(a[0], 0.0),
                      ust=100 * a[1], hata_m=g.hata_m[g.dogru].median()))
    return pd.DataFrame(r)


def tablo(t, o):
    d = t.drop_duplicates(["yer", "tohum"])
    for tur, g in d.groupby("tur"):
        print(f"{tur}: {g.yer.nunique()} yer, {len(g)} yol; şerit gerçek yeri %{100 * g.serit_icinde.mean():.1f} içeriyor, "
              f"eşlemeden önce medyan hata {g.dunya_hatasi_km.median():.1f} km")
    print("\ndoğru bulma, %  (gerçek profil | benzetim)")
    print(f"  {'':6}{'km':>4}{'yer':>5}{'yol':>5}" + "".join(f"{y:>32}" for y in YONTEM))
    for (tur, uz), g in o.groupby(["tur", "uzunluk_km"]):
        h = g.set_index(["yontem", "kaynak"])
        f = lambda y, k: f"{h.loc[(y, k)].dogru:.0f} ({h.loc[(y, k)].alt:.0f}-{h.loc[(y, k)].ust:.0f})"
        print(f"  {tur:6}{uz:4d}{g.yer.iloc[0]:5d}{g.n.iloc[0]:5d}" + "".join(f"{f(y, 'nac') + ' | ' + f(y, 'yapay'):>32}" for y in YONTEM))

    p = t.pivot(index=["tur", "yer", "tohum", "uzunluk_km", "yontem"], columns="kaynak", values="dogru").astype(int)
    p["fark"] = p.nac - p.yapay
    print("\naynı yolda gerçek eksi benzetim, puan (yer yer örneklenmiş %95 aralık), bütün yerler birlikte:")
    for uz, g in p.reset_index().groupby("uzunluk_km"):
        print(f"  {uz:3d} km " + "".join(f"{y}: {100 * x.fark.mean():+.1f} ({100 * a[0]:+.1f}, {100 * a[1]:+.1f})".rjust(34)
                                          for y in YONTEM for x in [g[g.yontem == y]] for a in [aralik(x, "fark")]))
    n = t[t.kaynak == "nac"]
    q = n.pivot(index=["tur", "yer", "tohum", "uzunluk_km"], columns="yontem", values="dogru").astype(int).reset_index()
    print("\ngerçek profil, aynı yolda iki aşama eksi öteki yöntem, puan, bütün yerler birlikte:")
    for uz, g in q.groupby("uzunluk_km"):
        s = []
        for b in ("serit", "genis"):
            x = g.assign(f=g.iki_asama - g[b])
            a = aralik(x, "f")
            s.append(f"{b}: {100 * x.f.mean():+.1f} ({100 * a[0]:+.1f}, {100 * a[1]:+.1f})".rjust(30))
        print(f"  {uz:3d} km " + "".join(s))
    print("\nyer başına doğru bulma, %, iki aşama (gerçek / benzetim) ve haritanın yol boyunca gerçekten farkı")
    y = t[t.yontem == "iki_asama"].pivot_table(index=["tur", "yer"], columns=["uzunluk_km", "kaynak"], values="dogru", aggfunc="mean") * 100
    f = d.groupby(["tur", "yer"])[["harita_farki_std_m", "harita_farki_en_cok_m"]].median()
    for i, x in y.iterrows():
        print(f"  {i[0]:6}{i[1]:14}" + "".join((f"{x[(u, 'nac')]:.0f} / {x[(u, 'yapay')]:.0f}" if np.isfinite(x[(u, "nac")]) else "-").rjust(12)
                                                for u in sorted(t.uzunluk_km.unique()))
              + f"   std {f.loc[i].harita_farki_std_m:.1f} m, en çok {f.loc[i].harita_farki_en_cok_m:.0f} m")
    i = t[t.yontem == "iki_asama"]
    print("\niki aşamada geniş aramanın başlatıldığı yollar, %:")
    print("  " + (100 * i.groupby(["kaynak", "uzunluk_km"]).genisledi.mean().astype(float)).round(1).unstack().to_string().replace("\n", "\n  "))
    print("doğru bulununca medyan hata, m (iki aşama):")
    print("  " + i[i.dogru].groupby(["kaynak", "uzunluk_km"]).hata_m.median().round(0).unstack().to_string().replace("\n", "\n  "))
    print("aranan şeridin harita dışında kalan payı, yer ortalaması %:", (100 * d.groupby("yer").karo_disi.mean()).round(1).to_dict())
    k = n[~n.dogru & (n.gercek_maliyet < n.maliyet - .01) & ((n.yontem == "genis") | n.serit_icinde)]
    print("gerçek profilde kaba aramanın kaçırdığı (gerçek yer daha iyi oturduğu halde bulunamayan):")
    print("  " + k.groupby(["yontem", "uzunluk_km"]).size().unstack(fill_value=0).to_string().replace("\n", "\n  "))


def uctan_uca(t):
    d = t.drop_duplicates(["kaynak", "yer", "tohum"])
    for ka, g in d.groupby("kaynak"):
        a = 100 * aralik(g, "serit_icinde")
        print(f"{UCTAN[ka][0]}: {len(g)} yol, şerit gerçek yeri %{100 * g.serit_icinde.mean():.1f} ({a[0]:.1f}-{a[1]:.1f}) içeriyor, eşlemeden önce medyan hata "
              + ", ".join(f"{tur} {x.dunya_hatasi_km.median():.1f} km" for tur, x in g.groupby("tur")))
    o = oranlar(t)
    print("\ndoğru bulma, %, uçtan uca gerçek veri | yalnız arazisi gerçek")
    print(f"  {'':6}{'km':>4}{'yer':>5}{'yol':>10}" + "".join(f"{y:>36}" for y in YONTEM))
    for (tur, uz), g in o.groupby(["tur", "uzunluk_km"]):
        h = g.set_index(["yontem", "kaynak"])
        f = lambda y, k: f"{h.loc[(y, k)].dogru:.0f} ({h.loc[(y, k)].alt:.0f}-{h.loc[(y, k)].ust:.0f})"
        n = [int(h.loc[("serit", k)].n) for k in UCTAN]
        print(f"  {tur:6}{uz:4d}{g.yer.iloc[0]:5d}{f'{n[0]} | {n[1]}':>10}" + "".join(f"{f(y, 'uctan') + ' | ' + f(y, 'nac'):>36}" for y in YONTEM))
    i = t[t.yontem == "iki_asama"]
    print("\niki aşamada geniş aramanın başlatıldığı yollar, %:")
    print("  " + (100 * i.groupby(["kaynak", "uzunluk_km"]).genisledi.mean().astype(float)).round(1).unstack().to_string().replace("\n", "\n  "))
    print("doğru bulununca medyan hata, m (iki aşama):")
    print("  " + i[i.dogru].groupby(["kaynak", "uzunluk_km"]).hata_m.median().round(0).unstack().to_string().replace("\n", "\n  "))
    x = i[(i.kaynak == "uctan") & ~i.serit_icinde].groupby("uzunluk_km").dogru.agg(["sum", "size"])
    print("uçtan uca, şeridin gerçek yeri içermediği yollarda iki aşamanın bulduğu:", ", ".join(f"{u} km {int(r['sum'])}/{int(r['size'])}" for u, r in x.iterrows()))
    return o


def ciz(o, yol, KAYNAK=KAYNAK):
    ink, ikincil, izgara = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": ink, "axes.edgecolor": izgara,
                         "xtick.color": ikincil, "ytick.color": ikincil, "axes.labelcolor": ikincil})
    uz = sorted(o.uzunluk_km.unique())
    fig, eks = plt.subplots(2, 3, figsize=(9.6, 6.2), sharex=True, sharey=True, layout="constrained")
    for i, (tur, tur_ad) in enumerate(TUR.items()):
        for ax, (yo, yo_ad) in zip(eks[i], YONTEM.items()):
            for j, (ka, (et, renk, im)) in enumerate(KAYNAK.items()):
                g = o[(o.tur == tur) & (o.yontem == yo) & (o.kaynak == ka)].sort_values("uzunluk_km")
                x = np.array([uz.index(u) for u in g.uzunluk_km]) + (j - .5) * .14
                ax.vlines(x, g.alt, g.ust, color=renk, lw=1.2, alpha=.6)
                k = (g.uzunluk_km < 20).to_numpy()                    # 20 km ayrı yollar, çizgiyle bağlanmaz
                ax.plot(x[k], g.dogru[k], color=renk, lw=2, solid_capstyle="round")
                ax.plot(x, g.dogru, color=renk, lw=0, marker=im, ms=8, mec="white", mew=1.6, label=et)
            ax.set_title(f"{tur_ad}, {yo_ad[0].lower() + yo_ad[1:]}", loc="left", fontsize=10.5, color=ink)
            ax.set_xticks(range(len(uz)), [str(k) for k in uz])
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
    fig.legend(*eks[0][0].get_legend_handles_labels(), frameon=False, loc="outside upper left", ncols=2, labelcolor=ink)
    fig.savefig(yol, dpi=200, facecolor="white")
    print("\nyazıldı:", yol)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+")
    p.add_argument("--uctan-uca", nargs="+", default=[])
    p.add_argument("--grafik", default="")
    a = p.parse_args()
    t = oku(a.csv)
    if a.uctan_uca:
        t = pd.concat([t[t.kaynak == "nac"], oku(a.uctan_uca).assign(kaynak="uctan")], ignore_index=True)
        o = uctan_uca(t)
        if a.grafik:
            ciz(o, a.grafik, UCTAN)
        return
    o = oranlar(t)
    tablo(t, o)
    if a.grafik:
        ciz(o, a.grafik)


if __name__ == "__main__":
    main()
