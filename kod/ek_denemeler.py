"""İki ek denemenin özeti: yönü hiç bilinmeyen araç (yon_alan*.csv) ve olasılık olarak kullanılan gök bilgisi (olasilik_*.csv).

    python kod/ek_denemeler.py
"""
import numpy as np
import pandas as pd

import alan_cozumle as ac
from ek_cozumle import capraz_aralik, goruntu_no, uctan_tablosu
from nac_sinama import DENIZ, YER

KARE = {10: "yon_alan", 30: "yon_alan", 100: "yon_alan_100"}
KARAR = "toplam"                         # geliştirme yollarında seçildi (olasilik_denemesi.py)


def _yol(P, Q, n=1000, tohum=6):
    """İki aramanın %90 yolu ve farkı (Q - P), aynı yollar yeniden örneklenerek: ((P, alt, üst), (Q, ...), (fark, ...))."""
    rng, L = np.random.default_rng(tohum), P.columns.values.astype(float)
    f = lambda i: (ac.gereken(P.values[i].mean(0), L), ac.gereken(Q.values[i].mean(0), L))
    p, q = f(np.arange(len(P)))
    B = np.array([f(rng.integers(len(P), size=len(P))) for _ in range(n)])
    a = lambda x: tuple(np.quantile(x[np.isfinite(x)], (.025, .975)))
    return (p, *a(B[:, 0])), (q, *a(B[:, 1])), (q - p, *a(B[:, 1] - B[:, 0]))


def yon():
    """{(arazi, kare): (yön bilinirken, bilinmezken, fark, yol sayısı, {uzunluk: (bilinirken %, bilinmezken %)})}"""
    t, r = pd.read_csv("sonuclar/alan.csv"), {}
    for km, dosya in KARE.items():
        y = pd.read_csv(f"sonuclar/{dosya}.csv")
        y = y[y.alan == f"kare_{km}"]
        for ar, g in y.groupby("arazi"):
            Q = g.assign(d=(g.hata_m < 500).astype(float)).pivot(index="tohum", columns="uzunluk_km", values="d")
            x = t[(t.arazi == ar) & (t.alan == f"kare_{km}") & t.tohum.isin(Q.index) & t.uzunluk_km.isin(Q.columns)]
            P = x.assign(d=(x.hata_m < 500).astype(float)).pivot(index="tohum", columns="uzunluk_km", values="d").loc[Q.index]
            r[ar, km] = (*_yol(P, Q), len(Q), {float(u): (100 * P[u].mean(), 100 * Q[u].mean()) for u in Q})
    return r


def olasilik_alan():
    """{arazi: (yükseklik yolu, dönüklük yolu, fark), ...} ve yıldız kamerası; bütün yollar (alan hepsinde aracı içerir)."""
    t, r = pd.read_csv("sonuclar/olasilik_alan.csv"), {}
    t = t[t.karar == KARAR].assign(d=lambda x: (x.hata_m < 500).astype(float))
    for ar, g in t.groupby("arazi"):
        P = {y: x.pivot(index="tohum", columns="uzunluk_km", values="d") for y, x in g.groupby("yontem")}
        r[ar] = dict(donukluk=_yol(P["donukluk"], P["yukseklik"]), yildiz=_yol(P["yildiz"], P["donukluk"]))
    return r


def olasilik_satirlari():
    """Olasılıklı aramanın uçtan uca satırları (seçilen kararla)."""
    t = pd.read_csv("sonuclar/olasilik_uctan.csv")
    return t[t.karar == KARAR].assign(dogru=lambda x: x.hata_m < 500)


def genis_tablo():
    """Uçtan uca denemenin bütün aramaları yan yana: yer, tohum, uzunluk_km, tur ve arama başına doğru (1) / yanlış (0)."""
    p = olasilik_satirlari().assign(d=lambda x: x.dogru.astype(float)).pivot(index=["yer", "tohum", "uzunluk_km"], columns="yontem", values="d")
    u = uctan_tablosu()
    k = u.pivot(index=["yer", "tohum", "uzunluk_km"], columns="yontem", values="dogru").astype(float)
    k = k.rename(columns=dict(yuk_iki="kusak_kare", iki_asama="serit_kare", yukseklik="kusak"))
    c = pd.concat([pd.read_csv(f"sonuclar/{q}.csv") for q in ("cekim_uctan_uca", "cekim_uctan_uca_20km")])
    c = c[c.yontem == "iki_asama"].assign(d=lambda x: (x.hata_m < 500).astype(float), a=lambda x: "cekim_" + x.cekim).pivot(index=["yer", "tohum", "uzunluk_km"], columns="a", values="d")
    h = pd.read_csv("sonuclar/hata_iki_asama.csv")
    h = (h[h.yontem == "iki_asama"].set_index(["yer", "tohum", "uzunluk_km"]).hata_m < 500).astype(float).rename("tekerlek")
    return k.join(p).join(c).join(h).reset_index().assign(tur=lambda x: np.where(x.yer.isin(DENIZ), "deniz", "yayla"))


def yer_ozeti():
    """Yer başına: arazi türü, pürüz (harita, 5 km'lik yolun doğrudan sapması), harita farkı, oranları ve 2 / 5 / 10 km'de doğru yüzdesi (şerit, sonra kare)."""
    a = pd.concat([pd.read_csv(f"sonuclar/nac_adaylari{q}.csv") for q in ("", "_kuzey")]).set_index("ad").loc[list(YER)]
    f = pd.read_csv("sonuclar/yukseklik_uctan.csv").drop_duplicates(["yer", "tohum"]).groupby("yer").harita_farki5_std_m.median()
    u = uctan_tablosu()
    d = 100 * u[u.yontem == "iki_asama"].pivot_table(index="yer", columns="uzunluk_km", values="dogru", aggfunc="mean")
    r = pd.DataFrame(dict(enlem=a.enlem, boylam=a.boylam, puruz=a.engebe_m, fark=f)).assign(oran=lambda x: x.puruz / x.fark, tur=lambda x: np.where(x.index.isin(DENIZ), "deniz", "yayla"))
    return r.join(d[[2, 5, 10]]).loc[list(YER)]


def ayrim(esik=10.0):
    """En iyi yer ile ondan 500 m'den uzak en iyi ikinci yer arasındaki maliyet farkı eşiği aşınca: {(tur, km): (kabul edilen, bunlardan doğru, bütün yollar)}."""
    u = uctan_tablosu()
    i = u[u.yontem == "iki_asama"]
    return {k: (int((g.ikinci_fark > esik).sum()), int(g.dogru[g.ikinci_fark > esik].sum()), len(g)) for k, g in i.groupby(["tur", "uzunluk_km"])}


def olasilik_uctan():
    """Uçtan uca denemenin 10 km'lik yollarında doğru sayıları ve aynı yollarda farklar (puan), arazi türüne göre."""
    p, fark = genis_tablo(), {}
    p = p[p.uzunluk_km <= 10]
    for (tur, uz), g in p.groupby(["tur", "uzunluk_km"]):
        for a, b in (("donukluk", "yukseklik"), ("yukseklik", "kusak_kare"), ("donukluk", "serit_kare"), ("serit_kare", "kusak_kare"), ("kusak_kare", "genis")):
            g = g.assign(f=100 * (g[a] - g[b]))
            fark[tur, uz, a, b] = (g.f.mean(), *capraz_aralik(g, "f"))
    o = p.groupby(["tur", "uzunluk_km"])[["genis", "kusak_kare", "serit_kare", "yukseklik", "donukluk"]]
    return o.sum().astype(int).assign(n=o.size()), fark


FARK = (("genis", "kusak_kare"), ("genis", "serit_kare"), ("genis", "yukseklik"), ("genis", "donukluk"), ("yukseklik", "donukluk"), ("kusak_kare", "serit_kare"))


def yol90(aramalar=("genis", "kusak_kare", "serit_kare", "yukseklik", "donukluk"), tekrar=2000, tohum=12):
    """Bütün yollarla (alanın aracı içermediği yollar, geri dönüş ve arama kusurları içinde) %90 başarı için gereken yol, km.

    1-10 km'lik yollar. Yerler ve görüntüler birlikte yeniden örneklenir (capraz_aralik gibi). Döner: {(tur, arama ya da (a, b) farkı): (değer, alt, üst)}
    """
    p, r = genis_tablo(), {}
    for tur, g in p[p.uzunluk_km <= 10].groupby("tur"):
        P = {m: g.pivot(index=["yer", "tohum"], columns="uzunluk_km", values=m) for m in aramalar}
        ix, L = P["genis"].index, P["genis"].columns.values.astype(float)
        yer, gor, rng = pd.factorize(ix.get_level_values(0))[0], np.array([goruntu_no(a, b) for a, b in ix]), np.random.default_rng(tohum)
        n, W = yer.max() + 1, [np.ones(len(ix))]
        while len(W) <= tekrar:
            w = np.bincount(rng.integers(n, size=n), minlength=n)[yer] * np.bincount(rng.integers(59, size=59), minlength=59)[gor]
            W += [w] if w.sum() else []
        W = np.array(W, float)
        W /= W.sum(1, keepdims=True)
        Y = {m: np.array([ac.gereken(q, L) for q in W @ v.values]) for m, v in P.items()}
        for k, z in [*Y.items(), *(((a, b), Y[a] - Y[b]) for a, b in FARK)]:
            s = z[1:][np.isfinite(z[1:])]
            r[tur, k] = (z[0], *(np.quantile(s, (.025, .975)) if len(s) else (np.nan, np.nan)), 1 - len(s) / tekrar)
    return r


if __name__ == "__main__":
    k = lambda x: f"{x[0]:.2f} ({x[1]:.2f}, {x[2]:.2f})"
    print("Yön hiç bilinmiyorsa: %90 başarı için gereken yol, km (aynı yollar)")
    for (ar, km), (p, q, f, n, o) in yon().items():
        print(f"  {ar} {km} km kare, n={n}: yön bilinirken {k(p)}, bilinmezken {k(q)}, fark {k(f)}")
        print("      doğru %, bilinirken / bilinmezken: " + ", ".join(f"{u:g} km {a:.0f}/{b:.0f}" for u, (a, b) in o.items()))
    print("\nGök bilgisi olasılık olarak: %90 yolu, km")
    for ar, d in olasilik_alan().items():
        print(f"  {ar}: yalnız yükseklik {k(d['donukluk'][1])}, dönüklükle {k(d['donukluk'][0])}, dönüklüğün kazancı {k(d['donukluk'][2])}; yıldız kamerası {k(d['yildiz'][0])}, kazancı {k(d['yildiz'][2])}")
    s, f = olasilik_uctan()
    print("\nGerçek görüntü + gerçek arazi, doğru sayıları\n" + s.to_string())
    for (tur, uz, a, b), x in f.items():
        print(f"  {tur} {uz} km {a} - {b}: {x[0]:+.1f} ({x[1]:+.1f}, {x[2]:+.1f}) puan")
    print("\nBütün yollarla %90 başarı için gereken yol, km (son sayı: 10 km'de de %90'a ulaşamayan yeniden örneklemelerin payı)")
    for (tur, m), x in yol90().items():
        print(f"  {tur} {m}: {x[0]:.2f} ({x[1]:.2f}, {x[2]:.2f}) {x[3]:.3f}")
