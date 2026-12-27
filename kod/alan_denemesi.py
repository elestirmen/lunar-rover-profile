"""Alan denemesi: gökten gelen kaba konum, arazi eşlemenin gerektirdiği yolu ne kadar kısaltıyor?

Aynı yer, yol, tarih ve ölçümle yalnız arama alanı değişir:

    dunya        tek Dünya görüntüsü + eğimölçer (dar, uzun şerit; görüntü hataları ilk denemeden)
    dunya_gunes  dönüklük görüntüden değil Güneş algılayıcısından (0,1 derece)
    yildiz       yıldız kamerası + eğimölçer; yalnız eğimölçer hatası kalır
    kare_10 ... kare_300   kenarı bu kadar km olan kare; kare_300 "gök gözlemi yok" durumudur

Gök gözlemli alanlar gerçek yeri tasarımda %95 içerir (serit.KAPSAMA), kareler her zaman içerir. Aracın yönü bütün
durumlarda aynı hatayla bilinir. Güneş her denemede ufkun en az 5 derece üstündedir.

    python kod/alan_denemesi.py --n 8 --tohum 100 --hatasiz --cikti sonuclar/alan_saglama.csv
    python kod/alan_denemesi.py --n 200 --tohum 70000 --cikti sonuclar/alan.csv
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import serit as s

UZUNLUK_KM = (0.5, 1, 1.5, 2, 3, 5, 7, 10, 15, 20)
KARE_KM = (10, 30, 100, 300)
GUNES_HATASI = 0.1 * s.D2R               # cozumle.py'deki Güneş algılayıcısı hatası
Z = 2.2414                               # iki yanlı %97,5


def gok_tablosu(csv, kamera):
    """İlk denemenin görüntü hataları ve o tarihlerde Dünya ile Güneş'in Ay'a bağlı eksenlerdeki yönü."""
    import benzetim
    benzetim.hazirla()
    d = pd.read_csv(csv)
    d = d[(d.kamera == kamera) & (d.dunya_aydinligi < .95)]
    satir = []
    for r in d.itertuples():
        rE, rS, RMi, _ = benzetim.geometri(r.jd_tdb)
        e, g = RMi @ rE, RMi @ rS
        satir.append(dict(e=tuple(e / np.linalg.norm(e)), g=tuple(g / np.linalg.norm(g)),
                          donme=np.radians(r.donme_hatasi_der), dar_km=r.hata_dunya_yonu_km))
    return dict(satir=satir, donme_ust=float(np.radians(d.donme_hatasi_der.abs().quantile(s.KAPSAMA))))


def _yay(e, teta_o, fi_o, yt, yf):
    """teta x fi yay parçası üstünde aday yerler (enlem, boylam ızgarası)."""
    u, v = s.kutupsal(e)
    a = s.ARAMA_ADIMI * s.PIKSEL_M / s.RM
    t = teta_o + np.arange(-yt, yt + a, a)
    f = fi_o + np.arange(-yf, yf + a / np.sin(teta_o), a / np.sin(teta_o))
    T, F = np.meshgrid(t, f, indexing="ij")
    P = np.cos(T)[..., None] * e + np.sin(T)[..., None] * (np.cos(F)[..., None] * u + np.sin(F)[..., None] * v)
    return np.arcsin(P[..., 2]), np.arctan2(P[..., 1], P[..., 0])


def _kare(rng, lat, lon, kenar_km):
    """Gerçek yeri rastgele bir köşesinde içeren kare; karonun içinde kalacak kadar kaydırılır."""
    y = kenar_km * 500 / s.RM
    pay = y + (UZUNLUK_KM[-1] * 1100 + 1000) / s.RM
    ol = np.clip(lat + rng.uniform(-.9, .9) * y, -30 * s.D2R + pay, -pay)
    yb, pb = y / np.cos(ol), pay / np.cos(abs(ol) + pay)
    ob = np.clip(lon + rng.uniform(-.9, .9) * yb, pb, 45 * s.D2R - pb)
    a = s.ARAMA_ADIMI / s.PX_RAD
    return np.meshgrid(np.arange(ol + y, ol - y, -a), np.arange(ob - yb, ob + yb, a), indexing="ij")


def deneme(tohum, arazi, gok, hata=1.0):
    rng = np.random.default_rng([tohum, list(s.ARAZI).index(arazi), 7])
    while True:                                                  # Güneş ufkun üstünde, Dünya'dan yeterince uzakta
        d = gok["satir"][rng.integers(len(gok["satir"]))]
        e, g = np.array(d["e"]), np.array(d["g"])
        yol = s.yol_uret(rng, arazi, e)
        c = s.birim(yol["lat"], yol["lon"])
        aci = np.arccos(np.clip(e @ g, -1, 1))
        if np.degrees(np.arcsin(c @ g)) > 5 and 15 < np.degrees(aci) < 165:
            break
    o = s.olc(rng, yol, hata)
    kesit = {uz: int(round(uz * 1000 / s.ADIM / s.ORNEK)) for uz in UZUNLUK_KM}
    u, v = s.kutupsal(e)
    teta, fi = yol["teta"], np.arctan2(c @ v, c @ u)
    e1, e2 = rng.normal(0, s.EGIMOLCER, 2)                       # aynı eğimölçer hatası üç gök durumunda da kullanılır
    gunes = rng.normal(0, GUNES_HATASI) / np.sin(aci)
    dar = d["dar_km"] * 1000 / s.RM
    ye = Z * s.EGIMOLCER
    # ad: (teta hatası, fi hatası, teta yarısı, fi yarısı); fi'deki eğimölçer payı sin(teta) ile bölünür
    gokler = {"dunya": (e1 - dar, e2 / np.sin(teta) + d["donme"], np.hypot(ye, Z * 200 / s.RM), gok["donme_ust"]),
              "dunya_gunes": (e1 - dar, e2 / np.sin(teta) + gunes, np.hypot(ye, Z * 200 / s.RM), Z * GUNES_HATASI / np.sin(aci)),
              "yildiz": (e1, e2 / np.sin(teta), ye, 0.0)}
    ortak = dict(arazi=arazi, tohum=tohum, enlem=yol["lat"] / s.D2R, boylam=yol["lon"] / s.D2R,
                 dunya_yuksekligi=90 - teta / s.D2R, gunes_dunya_acisi=np.degrees(aci), profil_std_m=float(np.std(yol["z"])))
    satirlar = []

    def ara(ad, la, lo, alan, **ek):
        yari = s.RM * max(np.ptp(la), np.ptp(lo)) / 2 + UZUNLUK_KM[-1] * 1100 + 1000
        H, kose = s.harita_kes((la.min() + la.max()) / 2, (lo.min() + lo.max()) / 2, yari)
        adaylar, sure = s.kaba_ara(H, kose, la, lo, e, o, kesit)
        for uz, son in kesit.items():
            gercek = tuple(q[son * s.ORNEK] for q in yol["son"])
            t0 = time.perf_counter()
            x = adaylar[uz]
            J, _, bit = s.ince_oturt(H, kose, x[:, 0], x[:, 1], e, o, son)
            i = int(np.argmin(J))
            t1 = time.perf_counter()
            Jg = s.ince_oturt(H, kose, [yol["lat"]], [yol["lon"]], e, o, son)[0][0]        # yalnız tanı için
            satirlar.append(dict(ortak, alan=ad, alan_km2=alan, uzunluk_km=uz, maliyet=float(J[i]), gercek_maliyet=float(Jg),
                                 hata_m=float(s.uzaklik((bit[0][i], bit[1][i]), gercek)), sure_s=sure[uz] + t1 - t0, **ek))

    for ad, (ht, hf, yt, yf) in gokler.items():
        teta_o = teta + ht
        yf = np.hypot(yf, ye / np.sin(teta_o))
        ek = dict(icinde=bool(abs(ht) < yt and abs(hf) < yf), gok_hatasi_km=float(np.hypot(ht, np.sin(teta) * hf) * s.RM / 1000))
        if abs(hf) > 15 * s.D2R or abs(ht) > s.D2R:              # görüntü bütünüyle yanlış yön vermiş, alan karonun dışında
            satirlar += [dict(ortak, alan=ad, uzunluk_km=uz, hata_m=np.inf, **ek) for uz in kesit]
            continue
        la, lo = _yay(e, teta_o, fi + hf, yt, yf)
        ara(ad, la, lo, 4 * yt * yf * np.sin(teta_o) * s.RM ** 2 / 1e6, **ek)
    for k in KARE_KM:
        la, lo = _kare(rng, yol["lat"], yol["lon"], k)
        ara(f"kare_{k}", la, lo, float(k * k), icinde=True)
    return satirlar


def _is(a):
    return deneme(*a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arazi", nargs="+", default=list(s.ARAZI), choices=list(s.ARAZI))
    p.add_argument("--n", type=int, default=200, help="arazi türü başına deneme")
    p.add_argument("--tohum", type=int, default=70000, help="ilk rastgele tohum")
    p.add_argument("--dunya", default="sonuclar/ilk_deneme.csv", help="görüntü hatalarının alındığı dosya")
    p.add_argument("--kamera", default="orta")
    p.add_argument("--surec", type=int, default=min(12, max(1, (os.cpu_count() or 2) - 1)))
    p.add_argument("--hatasiz", action="store_true", help="sağlama: harita, odometri ve eğim hatası yok")
    p.add_argument("--hata", type=float, default=1.0, help="bütün araç ve harita hatalarının çarpanı")
    p.add_argument("--cikti", default="sonuclar/alan_yeni.csv")
    a = p.parse_args()

    t0 = time.time()
    gok = gok_tablosu(a.dunya, a.kamera)
    satirlar = []
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as havuz:
        isler = [havuz.submit(_is, (t, ar, gok, 0.0 if a.hatasiz else a.hata)) for t in range(a.tohum, a.tohum + a.n) for ar in a.arazi]
        for i, f in enumerate(as_completed(isler), 1):
            satirlar += f.result()
            if i % 50 == 0 or i == len(isler):
                print(f"{i}/{len(isler)}  ({time.time() - t0:.0f} s)", flush=True)
    t = pd.DataFrame(satirlar).sort_values(["arazi", "alan", "tohum", "uzunluk_km"])
    yol = Path(a.cikti)
    yol.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(yol, index=False)
    print("yazıldı:", yol)


if __name__ == "__main__":  # Windows'ta çoklu süreç için şart
    main()
