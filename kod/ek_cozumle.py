"""Dönüklüğün payı (yukseklik_*.csv) ve ilişkili araç hataları.

    python kod/ek_cozumle.py
"""
import numpy as np
import pandas as pd

import alan_cozumle as ac
from nac_cozumle import aralik
from nac_sinama import DENIZ


def alan_tablosu():
    """alan.csv + yalnız yükseklik (yukseklik_alan.csv)."""
    return pd.concat([pd.read_csv("sonuclar/alan.csv"), pd.read_csv("sonuclar/yukseklik_alan.csv")], ignore_index=True)


def uctan_tablosu():
    """Uçtan uca denemenin bütün aramaları: genis, serit, iki_asama (şerit, sonra kare), yukseklik ve yuk_iki (kuşak, sonra kare)."""
    import serit as s
    oku = lambda a, b: pd.concat([pd.read_csv(f"sonuclar/{q}.csv") for q in (a, b)], ignore_index=True)
    u, y = oku("uctan_uca", "uctan_uca_20km"), oku("yukseklik_uctan", "yukseklik_uctan_20km")
    g = u[u.yontem == "genis"].set_index(["yer", "tohum", "uzunluk_km"])
    k = []
    for r in y.to_dict("records"):
        sec, genis = s.iki_asama(r, g.loc[(r["yer"], r["tohum"], r["uzunluk_km"])].to_dict(), int(round(r["uzunluk_km"] * 1000 / s.ADIM / s.ORNEK)) + 1)
        gs = g.loc[(r["yer"], r["tohum"], r["uzunluk_km"])].sure_s
        k.append(dict(r, yontem="yuk_iki", hata_m=sec["hata_m"], maliyet=sec["maliyet"], genisledi=genis, sure_s=r["sure_s"] + (gs if genis else 0)))
    t = pd.concat([u, y, pd.DataFrame(k)], ignore_index=True)
    t["dogru"] = t.hata_m < 500
    return t.assign(tur=np.where(t.yer.isin(DENIZ), "deniz", "yayla"))


def goruntu_no(yer, tohum):
    """Bu yola hangi uydu görüntüsünün hatası verildi (serit.deneme'nin ilk rastgele sayısı)."""
    import nac_sinama as n
    return int(np.random.default_rng([tohum, 100 + n.YER.index(yer)]).integers(59))


def capraz_aralik(g, deger, tekrar=4000, tohum=8):
    """Yerler ve görüntüler birlikte yeniden örneklenir (çapraz, çarpımsal ağırlık), sonra ağırlıklı ortalama."""
    rng = np.random.default_rng(tohum)
    yer = pd.factorize(g.yer)[0]
    gor = np.array([goruntu_no(a, b) for a, b in zip(g.yer, g.tohum)])
    v, r = g[deger].to_numpy(float), []
    for _ in range(tekrar):
        w = np.bincount(rng.integers(yer.max() + 1, size=yer.max() + 1), minlength=yer.max() + 1)[yer] * np.bincount(rng.integers(59, size=59), minlength=59)[gor]
        if w.sum():
            r.append((w * v).sum() / w.sum())
    return np.quantile(r, (.025, .975))


def alan_farklari():
    """%90 yolu farkları, bütün alanların aracı içerdiği yollarda: {(arazi, a, b): (fark, alt, üst)}, yol sayıları."""
    t = alan_tablosu()
    t["d"] = (t.hata_m < 500).astype(float)
    rng, r, say = np.random.default_rng(4), {}, {}
    for ar, g in t.groupby("arazi"):
        g = g[g.alan.isin(["kare_300", "yukseklik", "dunya", "dunya_gunes", "yildiz"])]
        ic = g.groupby("tohum").icinde.all()
        g = g[g.tohum.isin(ic[ic].index)]
        P = {a: x.pivot(index="tohum", columns="uzunluk_km", values="d") for a, x in g.groupby("alan")}
        L, n = P["dunya"].columns.values.astype(float), len(P["dunya"])
        f = lambda a, i: ac.gereken(P[a].values[i].mean(0), L)
        B, say[ar] = [rng.integers(n, size=n) for _ in range(1000)], n
        for a, b in (("kare_300", "yukseklik"), ("yukseklik", "dunya"), ("dunya", "yildiz"), ("dunya", "dunya_gunes"), ("kare_300", "dunya"), ("kare_300", "yildiz")):
            z = np.array([f(a, i) - f(b, i) for i in B])
            z = z[np.isfinite(z)]
            r[ar, a, b] = (f(a, np.arange(n)) - f(b, np.arange(n)), *np.quantile(z, (.025, .975)))
    return r, say


def egim():
    """Kareler: alan 10 kat büyüyünce gereken yolun artışı ve aralığı; yollar yeniden örneklenip doğru yeniden kurulur."""
    t = pd.read_csv("sonuclar/alan.csv")
    t["d"] = (t.hata_m < 500).astype(float)
    rng, r = np.random.default_rng(6), {}
    x = np.log10([float(k[5:]) ** 2 for k in ac.KARE])
    for ar, g in t[t.alan.isin(ac.KARE)].groupby("arazi"):
        P = [g[g.alan == k].pivot(index="tohum", columns="uzunluk_km", values="d") for k in ac.KARE]
        L, n = P[0].columns.values.astype(float), len(P[0])
        f = lambda i: np.polyfit(x, [ac.gereken(p.values[i].mean(0), L) for p in P], 1)[0]
        b = np.array([f(rng.integers(n, size=n)) for _ in range(1000)])
        r[ar] = (f(np.arange(n)), *np.quantile(b[np.isfinite(b)], (.025, .975)))
    return r


def alan():
    t = pd.concat([pd.read_csv("sonuclar/alan.csv"), pd.read_csv("sonuclar/yukseklik_alan.csv")], ignore_index=True)
    t["d"] = (t.hata_m < 500).astype(float)
    rng = np.random.default_rng(4)
    print("Yapay arazi: %90 başarı için gereken yol, km (bütün alanlar gerçek yeri içerirken, aynı yollar)")
    for ar, g in t.groupby("arazi"):
        g = g[g.alan.isin(["kare_300", "yukseklik", "dunya", "yildiz"])]
        ic = g.groupby("tohum").icinde.all()
        g = g[g.tohum.isin(ic[ic].index)]
        P = {a: x.pivot(index="tohum", columns="uzunluk_km", values="d") for a, x in g.groupby("alan")}
        L, n = P["dunya"].columns.values.astype(float), len(P["dunya"])
        f = lambda a, i: ac.gereken(P[a].values[i].mean(0), L)
        alan_km = g.groupby("alan").alan_km2.median().round(0).astype(int).to_dict()
        print(f"  {ar} n={n}: " + ", ".join(f"{a} {f(a, np.arange(n)):.2f} ({alan_km[a]} km²)" for a in ("kare_300", "yukseklik", "dunya", "yildiz")))
        B = [rng.integers(n, size=n) for _ in range(1000)]
        for a, b in (("kare_300", "yukseklik"), ("yukseklik", "dunya")):
            z = np.array([f(a, i) - f(b, i) for i in B])
            z = z[np.isfinite(z)]
            print(f"     {a} - {b}: {f(a, np.arange(n)) - f(b, np.arange(n)):.2f} km ({np.quantile(z, .025):.2f}, {np.quantile(z, .975):.2f})")
        print("     doğru %, 1 / 1,5 / 2 / 3 / 5 km: " + " | ".join(f"{a} " + "/".join(f"{100 * P[a][u].mean():.0f}" for u in (1, 1.5, 2, 3, 5)) for a in ("kare_300", "yukseklik", "dunya")))


def uctan():
    u = pd.read_csv("sonuclar/uctan_uca.csv")
    y = pd.read_csv("sonuclar/yukseklik_uctan.csv")
    t = pd.concat([u[["yer", "tohum", "uzunluk_km", "yontem", "hata_m"]], y[["yer", "tohum", "uzunluk_km", "yontem", "hata_m"]]])
    t["d"] = (t.hata_m < 500).astype(float)
    p = t.pivot(index=["yer", "tohum", "uzunluk_km"], columns="yontem", values="d").reset_index()
    print(f"\nGerçek görüntü + gerçek arazi (300 yol); kuşağın ortanca alanı {y.alan_km2.median():.0f} km², gerçek yeri içeren %{100 * y.drop_duplicates(['yer', 'tohum']).icinde.mean():.1f}")
    for uz, g in p.groupby("uzunluk_km"):
        s = f"  {uz:2d} km doğru: " + ", ".join(f"{a} {int(g[a].sum())}" for a in ("genis", "yukseklik", "serit", "iki_asama"))
        for a, b in (("yukseklik", "genis"), ("serit", "yukseklik")):
            g = g.assign(f=100 * (g[a] - g[b]))
            q = aralik(g, "f")
            s += f" | {a} - {b}: {g.f.mean():+.1f} ({q[0]:+.1f}, {q[1]:+.1f})"
        print(s)


def hatalar():
    u = pd.read_csv("sonuclar/uctan_uca.csv")
    u = u[u.yontem == "serit"].set_index(["yer", "tohum", "uzunluk_km"]).hata_m < 500
    print("\nİlişkili araç hataları (temel hataların üstüne), şerit içi arama, doğru % ve aynı yollarda fark")
    print("  temel: " + " / ".join(f"{100 * u.xs(q, level=2).mean():.0f}" for q in (1, 2, 5, 10)) + "  (1 / 2 / 5 / 10 km)")
    for dosya, ad in (("kayma", "yön kayması, 5 km'de derece"), ("egim_iliski", "500 m ilişkili eğim, derece"), ("yol_iliski", "500 m ilişkili yol hatası, oran")):
        h = pd.read_csv(f"sonuclar/hata_{dosya}.csv")
        for k, g in h[h.yontem == "serit"].groupby("kat"):
            v = g.set_index(["yer", "tohum", "uzunluk_km"]).hata_m < 500
            f = (100 * (v.astype(float) - u.loc[v.index].astype(float))).rename("f").reset_index()
            s = []
            for q in (1, 2, 5, 10):
                x = f[f.uzunluk_km == q]
                a = aralik(x, "f")
                s.append(f"{100 * v.xs(q, level=2).mean():.0f} ({x.f.mean():+.0f}; {a[0]:+.0f}, {a[1]:+.0f})")
            print(f"  {ad} {k:g}: " + " / ".join(s))


if __name__ == "__main__":
    alan()
    uctan()
    hatalar()
