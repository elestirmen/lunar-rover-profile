"""Yön hiç bilinmiyorsa ne olur? Gökten yön bile gelmezse arazi eşleme her aday yerde 360 dereceyi de denemek zorundadır.

Yollar, ölçümler ve kareler alan denemesinin (sonuclar/alan.csv) aynısıdır; karşılaştırma, aynı karelerde yönü bilinen arama.
Kaba aramada her aday başlangıçta YON_ADIMI aralıkla bütün yönler denenir, yerin maliyeti en iyi yönünkidir. İnce oturtmada yön
serbesttir, önseli yoktur. İlk ADAY çukura giremeyeceği kesinleşen yerler yarıda bırakılır: kare toplamı yol uzadıkça azalmaz, bu
yüzden eleme sonucu değiştirmez (--sina bunu sınar).

    python kod/yon_denemesi.py --sina
    python kod/yon_denemesi.py --n 200 --kare 10 30 --cikti sonuclar/yon_alan.csv
    python kod/yon_denemesi.py --n 100 --kare 100 --cikti sonuclar/yon_alan_100.csv
"""
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd

import alan_denemesi as ad
import serit as s
import yukseklik_denemesi as yd

UZUNLUK_KM = (1, 2, 3, 5, 7, 10, 15)
YON_ADIMI = 2.0                          # derece
ELEME = (4, 8, 12, 16, 24, 32, 40, 56, 80, 100)       # bu örneklerden sonra yerler elenir


def _remap(H, c, r):
    """Düz dizideki yerlerde harita yüksekliği (cv2'nin boyut sınırı için 256 satıra bölünür)."""
    k = -len(c) % 256
    if k:
        c, r = np.pad(c, (0, k), mode="edge"), np.pad(r, (0, k), mode="edge")
    h = cv2.remap(H, c.reshape(256, -1), r.reshape(256, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
    return h[:-k] if k else h


def kaba_ara(H, kose, lat, lon, e, o, kesit, yonler, aday=s.ADAY, blok=256, eleme=ELEME):
    """serit.kaba_ara'nın yönü bilinmeyen hâli. Döner: uzunluk -> (lat, lon, maliyet, yön)."""
    a, b, yol, m = (np.float32(o[k]) for k in "absm")
    f, uzun = np.float32, max(kesit.values())
    pay = {q: (float(o["s"][:q + 1].mean()), *s._egim_payi(o["s"][:q + 1], o["egim_s"])) for q in {*kesit.values(), *eleme} if q <= uzun}
    maliyet = lambda q, t1, t2, t3: t3 - t1 * t1 / (q + 1) - (t2 * 1000 - t1 * f(pay[q][0])) ** 2 * f(pay[q][2] / pay[q][1])
    en_iyi, esik = {uz: np.empty((0, 4)) for uz in kesit}, dict.fromkeys(kesit, np.inf)
    for i in range(0, lat.shape[0], blok):
        for j in range(0, lat.shape[1], blok):
            la, lo = lat[i:i + blok, j:j + blok], lon[i:i + blok, j:j + blok]
            bicim = la.shape
            la, lo = la.ravel(), lo.ravel()
            yk, yd_ = (f(q) for q in s.dunya_yonu(la, lo, e))
            R0, C0 = (f(q) for q in s.piksel(la, lo, kose))
            taban = np.stack([yk, yd_, R0, C0, f(np.tan(la) / 2), f(1 / np.cos(la)), _remap(H, C0, R0)])
            Jm, Wm = ({uz: np.full(len(la), d, f) for uz in kesit} for d in (1e12, 0))
            for w in yonler:
                aw, bw = a * f(np.cos(w)) - b * f(np.sin(w)), a * f(np.sin(w)) + b * f(np.cos(w))
                x, t, kim = taban, np.zeros((3, len(la)), f), None
                for q in range(1, uzun + 1):
                    n_, d = (aw[q] * x[0] + bw[q] * x[1]) * f(1 / s.RM), (aw[q] * x[1] - bw[q] * x[0]) * f(1 / s.RM)
                    r = _remap(H, x[3] + (d + 2 * n_ * d * x[4]) * x[5] * f(s.PX_RAD), x[2] - (n_ - d * d * x[4]) * f(s.PX_RAD)) - x[6] - m[q]
                    t[0] += r
                    t[1] += r * (yol[q] / 1000)
                    t[2] += r * r
                    J = maliyet(q, *t) if q in pay else None
                    for uz, son in kesit.items():
                        if son == q:
                            tut = np.arange(len(la)) if kim is None else kim
                            iyi = J < Jm[uz][tut]
                            Jm[uz][tut[iyi]], Wm[uz][tut[iyi]] = J[iyi], w
                    if q in eleme and q < uzun:
                        kal = J <= max(esik[uz] for uz, son in kesit.items() if son > q) * 1.0001 + 1
                        if not kal.any():
                            break
                        if kal.mean() < .8:
                            x, t, kim = x[:, kal], t[:, kal], np.flatnonzero(kal) if kim is None else kim[kal]
            for uz in kesit:
                J = Jm[uz].reshape(bicim)
                c = np.flatnonzero(((J <= cv2.erode(J, np.ones((5, 5), np.uint8))) & (J < 1e12)).ravel())
                z = np.concatenate([en_iyi[uz], np.c_[la[c], lo[c], Jm[uz][c], Wm[uz][c]]])
                en_iyi[uz] = z[np.argsort(z[:, 2], kind="stable")[:aday]]
                if len(en_iyi[uz]) == aday:
                    esik[uz] = float(en_iyi[uz][-1, 2])
    return en_iyi


def deneme(tohum, arazi, gok, kareler, adim=YON_ADIMI, **ek):
    k = yd.alan_kur(tohum, arazi, gok)
    yol, o, e = k["yol"], k["o"], k["e"]
    kesit = {uz: int(round(uz * 1000 / s.ADIM / s.ORNEK)) for uz in UZUNLUK_KM}
    yonler = np.arange(0, 360, adim) * s.D2R + np.random.default_rng([tohum, 11]).uniform(0, adim) * s.D2R        # yön ağı aracın yönünü bilmez
    satir = []
    for km in kareler:
        ol, ob = k["kare"][km]
        y = km * 500 / s.RM
        yb, a = y / np.cos(ol), s.ARAMA_ADIMI / s.PX_RAD
        la, lo = np.meshgrid(np.arange(ol + y, ol - y, -a), np.arange(ob - yb, ob + yb, a), indexing="ij")
        H, kose = s.harita_kes(ol, ob, y * s.RM * 1.08 + UZUNLUK_KM[-1] * 1100 + 1000)
        t0 = time.perf_counter()
        adaylar = kaba_ara(H, kose, la, lo, e, o, kesit, yonler, **ek)
        sure = time.perf_counter() - t0
        for uz, son in kesit.items():
            x, gercek = adaylar[uz], tuple(q[son * s.ORNEK] for q in yol["son"])
            J, _, bit = s.ince_oturt(H, kose, x[:, 0], x[:, 1], e, o, son, yon0=x[:, 3])
            i = int(np.argmin(J))
            Jg, _, bg = s.ince_oturt(H, kose, [yol["lat"]], [yol["lon"]], e, o, son, yon0=[0.0])                  # yalnız tanı için
            satir.append(dict(arazi=arazi, tohum=tohum, alan=f"kare_{km}", alan_km2=float(km * km), icinde=True, uzunluk_km=uz, maliyet=float(J[i]),
                              gercek_maliyet=float(Jg[0]), hata_m=float(s.uzaklik((bit[0][i], bit[1][i]), gercek)), kaba_sure_s=sure))
    return satir


def sina(gok):
    """Elemeli ve elemesiz kaba arama aynı adayları vermeli."""
    for ar in s.ARAZI:
        k = yd.alan_kur(1000, ar, gok)
        ol, ob = k["kare"][30]
        a = s.ARAMA_ADIMI / s.PX_RAD
        y = 15000 / s.RM
        la, lo = np.meshgrid(np.arange(ol + y, ol - y, -a), np.arange(ob - y / np.cos(ol), ob + y / np.cos(ol), a), indexing="ij")
        H, kose = s.harita_kes(ol, ob, 15000 * 1.08 + 17500)
        kesit, yon = {1: 8, 5: 40, 10: 80}, np.arange(0, 360, 10.0) * s.D2R
        r = []
        for el in (ELEME, ()):
            t0 = time.perf_counter()
            r.append(kaba_ara(H, kose, la, lo, k["e"], k["o"], kesit, yon, blok=64, eleme=el))
            print(ar, "elemeli" if el else "elemesiz", f"{time.perf_counter() - t0:.1f} s")
        for uz in kesit:
            print("  ", uz, "km: aynı aday", int((np.abs(r[0][uz][:, :2] - r[1][uz][:, :2]).max(1) < 1e-9).sum()), "/", len(r[1][uz]),
                  f"en büyük maliyet farkı {np.abs(r[0][uz][:, 2] - r[1][uz][:, 2]).max():.3g}")
        x = s.kaba_ara(H, kose, la, lo, k["e"], k["o"], kesit, blok=64)[0]                                        # tek yön: eski arama
        z = kaba_ara(H, kose, la, lo, k["e"], k["o"], kesit, [0.0], blok=64)
        print("   tek yönde serit.kaba_ara ile en büyük bağıl maliyet farkı", max(float(np.abs(x[u][:20, 2] / z[u][:20, 2] - 1).max()) for u in kesit))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sina", action="store_true")
    p.add_argument("--n", type=int, default=200, help="arazi başına yol")
    p.add_argument("--tohum", type=int, default=70000)
    p.add_argument("--kare", nargs="+", type=int, default=[10, 30], choices=ad.KARE_KM)
    p.add_argument("--adim", type=float, default=YON_ADIMI)
    p.add_argument("--surec", type=int, default=12)
    p.add_argument("--cikti", default="sonuclar/yon_yeni.csv")
    a = p.parse_args()
    gok, t0, R = ad.gok_tablosu("sonuclar/ilk_deneme.csv", "orta"), time.time(), []
    if a.sina:
        return sina(gok)
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as h:
        isler = [h.submit(deneme, t, ar, gok, a.kare, a.adim) for t in range(a.tohum, a.tohum + a.n) for ar in s.ARAZI]
        for i, f in enumerate(as_completed(isler), 1):
            R += f.result()
            if i % 20 == 0 or i == len(isler):
                print(f"{i}/{len(isler)}  ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(R).sort_values(["arazi", "alan", "tohum", "uzunluk_km"]).to_csv(a.cikti, index=False)
    print("yazıldı:", a.cikti)


if __name__ == "__main__":
    main()
