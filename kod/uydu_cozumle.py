"""Gerçek bulut sınamasının tablosu, grafiği ve şerit denemeleri için hata tablosu.

    python kod/uydu_cozumle.py sonuclar/uydu_sinama.csv --grafik sonuclar/uydu_sinama.png --tablo sonuclar/uydu_dunya.csv

Aralıklar görüntü görüntü yeniden örneklenerek bulunur (aynı görüntünün yapay bulutlu tekrarları birlikte çekilir). --tablo,
serit_calistir.dunya_tablosu'nun beklediği biçimde yalnız gerçek görüntülerin hatalarını yazar. Merkez hatası orada Ay'daki
rastgele bir yerin düşey yönüne izdüşürülür.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CAP = {"genis": 30, "orta": 90, "dar": 390}
RM = 1737.4
KAPSAMA = .975                           # serit.KAPSAMA


def oku(yol):
    t = pd.read_csv(yol)
    t["d"] = t.donme_hatasi_der.abs()
    t["km_px"] = 1.9 / t.kamera.map(CAP) * np.pi / 180 * RM                   # Ay'da bir pikselin karşılığı
    t["merkez_km"] = np.hypot(t.merkez_dogu_px, t.merkez_guney_px) * t.km_px
    t["evre"] = np.where(t.gorunen_aydinlik >= .95, "dolun", np.where(t.gorunen_aydinlik < .03, "ince", "olagan"))
    return t


def aralik(g, f, n=2000, tohum=5):
    """Görüntüler yeniden çekilerek f(hatalar) için %95 aralık."""
    rng = np.random.default_rng(tohum)
    L = [x.to_numpy() for _, x in g.groupby("zaman").d]
    q = [f(np.concatenate([L[i] for i in rng.integers(len(L), size=len(L))])) for _ in range(n)]
    return np.quantile(q, (.025, .975))


OLCU = {"ortanca": np.median, "%90": lambda x: np.quantile(x, .9), "%97,5": lambda x: np.quantile(x, KAPSAMA)}


def tablo(t):
    for evre, ad in (("olagan", "olağan evre (görünen aydınlık %3-95)"), ("dolun", "dolun Dünya (%95 üstü)"), ("ince", "çok ince hilal (%3 altı)")):
        g = t[t.evre == evre]
        if g.empty:
            continue
        print(f"\n{ad}: {g.zaman.nunique()} görüntü")
        print(f"  {'piksel':>6} {'kaynak':>8} {'n':>5}" + "".join(f"{'dönme ' + k + ', der':>27}" for k in OLCU) + f"{'10° üstü':>10}{'merkez, km (ortanca / %95)':>29}{'Güneş yönünde px':>18}")
        for k, c in CAP.items():
            for q in ("gercek", "yapay"):
                x = g[(g.kamera == k) & (g.kaynak == q)]
                h = "".join(f"{f'{f(x.d):.2f} ({a[0]:.2f}-{a[1]:.2f})':>27}" for f in OLCU.values() for a in [aralik(x, f)])
                print(f"  {c:6d} {q:>8} {len(x):5d}{h}{f'%{100 * (x.d > 10).mean():.0f}':>10}{f'{x.merkez_km.median():.2f} / {x.merkez_km.quantile(.95):.2f}':>29}{x.merkez_gunes_px.median():18.2f}")
    g = t[t.evre == "olagan"]
    print("\naynı görüntüde gerçek / yapay oranı (ortancaların), %95 aralık:")
    rng = np.random.default_rng(3)
    for k, c in CAP.items():
        a = [x.d.to_numpy() for _, x in g[(g.kamera == k) & (g.kaynak == "gercek")].groupby("zaman")]
        b = [x.d.to_numpy() for _, x in g[(g.kamera == k) & (g.kaynak == "yapay")].groupby("zaman")]
        f = lambda i: np.median(np.concatenate([a[j] for j in i])) / np.median(np.concatenate([b[j] for j in i]))
        q = np.quantile([f(rng.integers(len(a), size=len(a))) for _ in range(2000)], (.025, .975))
        print(f"  {c} piksel: {f(range(len(a))):.2f} ({q[0]:.2f}-{q[1]:.2f})")
    print("\nuydu uydu, olağan evre, gerçek görüntü: dönme hatası ortancası ve işaretli ortalaması (yanlılık), derece")
    for (u, k), x in g[(g.kaynak == "gercek") & (g.kamera != "genis")].groupby(["uydu", "kamera"]):
        s = x.donme_hatasi_der
        print(f"  {u:11}{CAP[k]:4d} px  n {len(x):2d}  ortanca {x.d.median():.2f}  ortalama {s.mean():+.2f} ± {s.std() / np.sqrt(len(s)):.2f}")


def hata_tablosu(t, yol, tohum=11):
    """Gerçek görüntülerin hataları, şerit denemelerinin okuduğu sütunlarla."""
    g = t[(t.kaynak == "gercek") & (t.evre == "olagan")].copy()
    rng = np.random.default_rng(tohum)
    a = rng.uniform(0, 2 * np.pi, len(g))                                      # Ay'da rastgele yer: düşeyin görüntüdeki yönü
    g["hata_dunya_yonu_km"] = (g.merkez_dogu_px * np.cos(a) + g.merkez_guney_px * np.sin(a)) * g.km_px
    g["dunya_aydinligi"] = g.gorunen_aydinlik
    g[["kamera", "uydu", "zaman", "jd_tdb", "dunya_aydinligi", "donme_hatasi_der", "hata_dunya_yonu_km"]].to_csv(yol, index=False)
    print(f"\nyazıldı: {yol} ({len(g)} satır)")


def ciz(t, i, yol):
    ink, ikincil, izgara = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": ink, "axes.edgecolor": izgara, "xtick.color": ikincil, "ytick.color": ikincil, "axes.labelcolor": ikincil})
    fig, eks = plt.subplots(1, 3, figsize=(10.4, 3.7), sharey=True, layout="constrained")
    g = t[t.evre == "olagan"]
    for ax, (k, c) in zip(eks, CAP.items()):
        for q, et, renk, kal in (("yapay", "Yapay bulut", "#8a8a8a", 2), ("gercek", "Gerçek uydu görüntüsü", "#257de0", 2.4)):
            x = np.sort(g[(g.kamera == k) & (g.kaynak == q)].d)
            ax.step(np.r_[.004, x], np.r_[0, np.arange(1, len(x) + 1) / len(x) * 100], where="post", color=renk, lw=kal, label=et, solid_capstyle="round")
        if i is not None:
            x = np.sort(i[(i.kamera == k)].donme_hatasi_der.abs())
            ax.step(np.r_[.004, x], np.r_[0, np.arange(1, len(x) + 1) / len(x) * 100], where="post", color="#8a8a8a", lw=1.3, ls=(0, (2, 2)), label="Ay'dan bakış, yapay bulut")
        ax.set_xscale("log")
        ax.set_xlim(.01, 180)
        ax.set_xticks([.01, .1, 1, 10, 100], ["0,01", "0,1", "1", "10", "100"])
        ax.set_ylim(0, 101)
        ax.set_title(f"Dünya {c} piksel", loc="left", fontsize=10.5, color=ink)
        ax.set_xlabel("Dönüklük hatası (derece)")
        ax.grid(color=izgara, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, which="both")
        for s in ax.spines.values():
            s.set_visible(False)
    eks[0].set_ylabel("Hatası bundan küçük görüntüler (%)")
    fig.legend(*eks[0].get_legend_handles_labels(), frameon=False, loc="outside upper left", ncols=3, labelcolor=ink)
    fig.savefig(yol, dpi=200, facecolor="white")
    print("yazıldı:", yol)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--ilk", default="sonuclar/ilk_deneme.csv", help="Ay geometrisindeki yapay bulutlu deneme (grafikte kesik çizgi)")
    p.add_argument("--grafik", default="")
    p.add_argument("--tablo", default="")
    a = p.parse_args()
    t = oku(a.csv)
    tablo(t)
    if a.tablo:
        hata_tablosu(t, a.tablo)
    if a.grafik:
        i = pd.read_csv(a.ilk)
        ciz(t, i[i.dunya_aydinligi < .95], a.grafik)


if __name__ == "__main__":
    main()
