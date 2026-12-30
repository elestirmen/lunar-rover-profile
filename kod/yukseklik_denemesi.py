"""Diskin dönüklüğü ne katıyor? Yalnız Dünya'nın yüksekliği (diskin merkezi + eğimölçer) kullanılınca 300 km'lik karede kalan kuşak aranır.

Yollar, ölçümler, eğimölçer hataları ve kare, alan denemesinin (sonuclar/alan.csv) ve uçtan uca denemenin (sonuclar/uctan_uca.csv)
aynısıdır; rastgele sayılar aynı sırayla çekilir. Kuşak: Dünya'nın altındaki noktaya uzaklığı (teta) şeridin dar yarı boyu içinde
kalan yerler, karenin içinde.

    python kod/yukseklik_denemesi.py --tur alan --n 200 --cikti sonuclar/yukseklik_alan.csv
    python kod/yukseklik_denemesi.py --tur uctan --n 30 --cikti sonuclar/yukseklik_uctan.csv
    python kod/yukseklik_denemesi.py --tur uctan --n 20 --uzun --cikti sonuclar/yukseklik_uctan_20km.csv

harita_farki5_std_m: haritanın NAC'tan farkı, yolun ilk 5 km'si boyunca (makalede Şekil 7).
"""
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import alan_denemesi as ad
import nac_sinama as n
import serit as s
from serit_calistir import dunya_tablosu


def kusak_ara(yol, o, e, teta_o, ol, ob, uzunluk, ortak):
    """Merkezi (ol, ob) olan 300 km'lik karenin, teta_o çevresindeki kuşakla kesişimi."""
    y = s.GENIS_KM * 500 / s.RM
    yb = y / np.cos(ol)
    yt = 2.2414 * np.hypot(s.EGIMOLCER, 200 / s.RM)
    u, v = s.kutupsal(e)
    k = s.birim(*(q.ravel() for q in np.meshgrid(np.linspace(ol - y, ol + y, 61), np.linspace(ob - yb, ob + yb, 61))))
    orta = s.birim(ol, ob)
    f0 = np.arctan2(orta @ v, orta @ u)
    f = (np.arctan2(k @ v, k @ u) - f0 + np.pi) % (2 * np.pi) - np.pi
    a = s.ARAMA_ADIMI * s.PIKSEL_M / s.RM
    T, F = np.meshgrid(teta_o + np.arange(-yt, yt + a, a), f0 + np.arange(f.min(), f.max() + a / np.sin(teta_o), a / np.sin(teta_o)), indexing="ij")
    P = np.cos(T)[..., None] * e + np.sin(T)[..., None] * (np.cos(F)[..., None] * u + np.sin(F)[..., None] * v)
    la, lo = np.arcsin(P[..., 2]), np.arctan2(P[..., 1], P[..., 0])
    ic = (np.abs(la - ol) < y) & (np.abs(lo - ob) < yb)
    if not ic.any():
        return [dict(ortak, uzunluk_km=uz, alan_km2=0.0, hata_m=np.inf) for uz in uzunluk]
    j = ic.any(0)
    la, lo, ic = la[:, j], lo[:, j], ic[:, j]
    kesit = {uz: int(round(uz * 1000 / s.ADIM / s.ORNEK)) for uz in uzunluk}
    H, kose = s.harita_kes(ol, ob, y * s.RM * 1.08 + uzunluk[-1] * 1100 + 1000)
    adaylar, sure = s.kaba_ara(H, kose, la, lo, e, o, kesit, maske=ic)
    satir = []
    for uz, son in kesit.items():
        x = adaylar[uz]
        J, _, bit = s.ince_oturt(H, kose, x[:, 0], x[:, 1], e, o, son)
        i = int(np.argmin(J))
        satir.append(dict(ortak, uzunluk_km=uz, alan_km2=float(ic.sum() * (a * s.RM / 1000) ** 2), sure_s=sure[uz], maliyet=float(J[i]),
                          hata_m=float(s.uzaklik((bit[0][i], bit[1][i]), tuple(q[son * s.ORNEK] for q in yol["son"])))))
    return satir


def alan_kur(tohum, arazi, gok):
    """Alan denemesinin yolu, ölçümü, gök hataları (teta, fi) ve kareleri; alan_denemesi.deneme ile aynı rastgele sıra."""
    rng = np.random.default_rng([tohum, list(s.ARAZI).index(arazi), 7])
    while True:
        d = gok["satir"][rng.integers(len(gok["satir"]))]
        e, g = np.array(d["e"]), np.array(d["g"])
        yol = s.yol_uret(rng, arazi, e)
        c = s.birim(yol["lat"], yol["lon"])
        aci = np.arccos(np.clip(e @ g, -1, 1))
        if np.degrees(np.arcsin(c @ g)) > 5 and 15 < np.degrees(aci) < 165:
            break
    o = s.olc(rng, yol, 1.0)
    e1, e2 = rng.normal(0, s.EGIMOLCER, 2)
    rng.normal(0, ad.GUNES_HATASI)
    kare = {}
    for k in ad.KARE_KM:                                               # kareler alan denemesindeki sırayla çekilir; sonuncusu 300 km
        h1, h2 = rng.uniform(-.9, .9), rng.uniform(-.9, .9)
        y = k * 500 / s.RM
        pay = y + (ad.UZUNLUK_KM[-1] * 1100 + 1000) / s.RM
        ol = s.karoda_tut(yol["lat"] + h1 * y, pay)
        yb, pb = y / np.cos(ol), pay / np.cos(abs(ol) + pay)
        ob = np.clip(yol["lon"] + h2 * yb, pb, 45 * s.D2R - pb)
        kare[k] = ol, ob
    return dict(yol=yol, o=o, e=e, ht=e1 - d["dar_km"] * 1000 / s.RM, hf=e2 / np.sin(yol["teta"]) + d["donme"], hf_yildiz=e2 / np.sin(yol["teta"]), h_yildiz=e1, kare=kare)


def alan(tohum, arazi, gok):
    k = alan_kur(tohum, arazi, gok)
    yol, ht, (ol, ob) = k["yol"], k["ht"], k["kare"][300]
    ortak = dict(arazi=arazi, tohum=tohum, alan="yukseklik", icinde=bool(abs(ht) < 2.2414 * np.hypot(s.EGIMOLCER, 200 / s.RM)))
    return kusak_ara(yol, k["o"], k["e"], yol["teta"] + ht, ol, ob, ad.UZUNLUK_KM, ortak)


def uctan_kur(tohum, yer, dunya, uz=n.KISA):
    """Uçtan uca denemenin yolu, ölçümü, gök hataları ve karesi; nac_sinama / serit.deneme ile aynı rastgele sıra."""
    rng = np.random.default_rng([tohum, 100 + n.YER.index(yer)])
    d = dunya["satir"][rng.integers(len(dunya["satir"]))]
    e = np.array(d["e"])
    yol = n.yol_uret(rng, yer, e, uz[-1], "nac")
    o = s.olc(rng, yol, 1.0, 0.0)
    ht = -d["dar_km"] * 1000 / s.RM + rng.normal(0, s.EGIMOLCER)
    hf = d["donme"] + rng.normal(0, s.EGIMOLCER) / np.sin(yol["teta"])
    y = s.GENIS_KM * 500 / s.RM
    pay = y + (uz[-1] * 1100 + 1000) / s.RM
    ol = s.karoda_tut(yol["lat"] + rng.uniform(-.9, .9) * y, pay)
    yb, pb = y / np.cos(ol), pay / np.cos(abs(ol) + pay)
    ob = np.clip(yol["lon"] + rng.uniform(-.9, .9) * yb, pb, 45 * s.D2R - pb)
    return dict(yol=yol, o=o, e=e, ht=ht, hf=hf, kare={300: (ol, ob)})


def uctan(tohum, yer, dunya, uz=n.KISA):
    k = uctan_kur(tohum, yer, dunya, uz)
    yol, ht, (ol, ob) = k["yol"], k["ht"], k["kare"][300]
    H, kose = s.harita_kes(yol["lat"], yol["lon"], 8000)
    f5 = yol["z"][:81] - s.yukseklik(H, kose, *(np.asarray(q)[:81] for q in yol["son"]))
    ortak = dict(yer=yer, tohum=tohum, yontem="yukseklik", harita_farki5_std_m=float(np.std(f5)), icinde=bool(abs(ht) < 2.2414 * np.hypot(s.EGIMOLCER, 200 / s.RM)))
    return kusak_ara(yol, k["o"], k["e"], yol["teta"] + ht, ol, ob, uz, ortak)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tur", choices=("alan", "uctan"), required=True)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--uzun", action="store_true", help="20 km'lik yollar (tohum 125000)")
    p.add_argument("--yer", nargs="+", default=n.YER, choices=n.YER, help="yalnız bu yerler (uctan)")
    p.add_argument("--surec", type=int, default=10)
    p.add_argument("--cikti", required=True)
    a = p.parse_args()
    t0 = time.time()
    if a.tur == "alan":
        g, f = ad.gok_tablosu("sonuclar/ilk_deneme.csv", "orta"), alan
        isler = [(t, ar, g) for t in range(70000, 70000 + a.n) for ar in s.ARAZI]
    else:
        g, f = dunya_tablosu("sonuclar/uydu_dunya.csv", "orta", "sonuclar/ilk_deneme.csv"), uctan
        yer, uz, t1 = ([y for y in a.yer if y not in n.KISA_YER], n.UZUN, 125000) if a.uzun else (a.yer, n.KISA, 120000)
        isler = [(t, y, g, uz) for t in range(t1, t1 + a.n) for y in yer]
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as h:
        R = [x for r in h.map(f, *zip(*isler), chunksize=1) for x in r]
    pd.DataFrame(R).to_csv(a.cikti, index=False)
    print(f"{len(isler)} yol, {time.time() - t0:.0f} s, yazıldı: {a.cikti}")


if __name__ == "__main__":
    main()
