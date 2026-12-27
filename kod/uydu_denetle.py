"""Uydu görüntüleri yerine oturuyor mu? Kıyı çizgileri Blue Marble ile karşılaştırılır.

Her uydunun aydınlık görüntülerinden nokta nokta en koyu değer alınır (bulutsuz bileşik). 8 derecelik bölgelerde bileşiğin ve
haritanın ayrıntısı birbirine kaydırılarak eşleştirilir. Bölgelerin kaymasından diskin kayması, dönüklüğü ve ölçeği bulunur.
Dönüklük burada sıfıra yakın çıkmalı: sınamada "gerçek dönüklük" uydunun kendi yönelimi sayılıyor.

    python kod/uydu_denetle.py
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import mpl_toolkits.basemap_data as bd
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from scipy import ndimage as ndi

import uydu_oku as u
from uydu_kucult import CIKTI, ad

ADIM = .1                                # ızgara, derece
BMNG = Path(list(bd.__path__)[0]) / "bmng.jpg"
v = lambda a, o: np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)], -1)


def disk(uydu, zaman):
    d = np.load(CIKTI / ad(uydu, zaman))
    return u.Disk(uydu=uydu, zaman=zaman, r=d["r"].astype(np.float32), **{k: float(d[k]) for k in ("lon0", "H", "a", "b", "x0", "dx", "y0", "dy")}, goes=bool(d["goes"]))


def uydu_isle(a):
    uydu, zamanlar, lon0 = a
    la, lo = np.arange(60, -60, -ADIM) - ADIM / 2, lon0 + np.arange(-62, 62, ADIM) + ADIM / 2
    LO, LA = np.meshgrid(lo, la)
    P = v(np.radians(LA), np.radians(LO))
    en = np.full(LA.shape, np.inf, np.float32)
    for z in zamanlar:                                   # açık hava bileşiği
        d = disk(uydu, z)
        i, j, mu = d.nokta(LA, LO)
        s = v(*np.radians(u.gunes(z)))
        m0 = P @ s
        r = ndi.map_coordinates(d.r, [np.nan_to_num(i, nan=-9), np.nan_to_num(j, nan=-9)], order=1, cval=np.nan)
        en = np.fmin(en, np.where((m0 > .35) & (mu > .25), r / np.maximum(m0, .1), np.inf))
    en[~np.isfinite(en)] = np.nan
    with Image.open(BMNG) as im:
        b = np.asarray(im.convert("RGB"), np.float32) / 255
    b = np.where(b <= .04045, b / 12.92, ((b + .055) / 1.055) ** 2.4)
    deniz = np.clip((b[..., 2] - b[..., 0] * 1.08 - .012) / .038, 0, 1)
    h = b[..., 2] * (1 - deniz) + .02 * deniz
    k = 5400 / 360
    H = ndi.map_coordinates(ndi.gaussian_filter(h, .6), [(90 - LA) * k - .5, ((LO + 180) % 360) * k - .5], order=1, mode="nearest")
    ince = lambda x: ndi.gaussian_filter(x, .8) - ndi.gaussian_filter(x, 8)
    dolu = np.isfinite(en)
    A, B = ince(np.where(dolu, en, np.nanmedian(en))), ince(H)
    n, r, R = int(8 / ADIM), [], 6
    ref = disk(uydu, zamanlar[0])
    for i in range(R, A.shape[0] - n - R, n // 2):
        for j in range(R, A.shape[1] - n - R, n // 2):
            if dolu[i:i + n, j:j + n].mean() < .98:
                continue
            q = B[i:i + n, j:j + n]
            if q.std() < .004:
                continue
            q = (q - q.mean()) / q.std()
            c = np.array([[(lambda p: ((p - p.mean()) * q).mean() / p.std())(A[i + a:i + a + n, j + b:j + b + n]) for b in range(-R, R + 1)] for a in range(-R, R + 1)])
            a, b = np.unravel_index(c.argmax(), c.shape)
            if c[a, b] < .55 or a in (0, 2 * R) or b in (0, 2 * R):
                continue
            tep = lambda x, y, z: (x - z) / (2 * (x - 2 * y + z))
            da, db = a - R + tep(c[a - 1, b], c[a, b], c[a + 1, b]), b - R + tep(c[a, b - 1], c[a, b], c[a, b + 1])
            La, Lo = LA[i + n // 2, j + n // 2], LO[i + n // 2, j + n // 2]
            p0, p1 = ref.nokta(np.array([La]), np.array([Lo])), ref.nokta(np.array([La - da * ADIM]), np.array([Lo + db * ADIM]))
            r.append(dict(uydu=uydu, enlem=La, boylam=Lo, bagdasim=c[a, b], satir=p0[0][0], sutun=p0[1][0], dsatir=p1[0][0] - p0[0][0], dsutun=p1[1][0] - p0[1][0]))
    return pd.DataFrame(r)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cikti", default="sonuclar/uydu_oturma.csv")
    a = p.parse_args()
    t = pd.read_csv("sonuclar/uydu_adaylari.csv")
    lon0 = {"GOES-16": -75.2, "GOES-17": -137.2, "Himawari-8": 140.7}
    isler = [(s, list(g.sort_values("aydinlik", ascending=False).zaman[:22]), lon0[s]) for s, g in t.groupby("uydu")]
    with ProcessPoolExecutor(3) as h:
        R = pd.concat(h.map(uydu_isle, isler), ignore_index=True)
    R.to_csv(a.cikti, index=False, float_format="%.4f")
    for s, g in R.groupby("uydu"):
        d = disk(s, t[t.uydu == s].zaman.iloc[0])
        o = np.array([(0 - d.y0) / d.dy, (0 - d.x0) / d.dx])            # diskin merkezi
        y, x = g.satir.to_numpy() - o[0], g.sutun.to_numpy() - o[1]
        G = np.r_[np.c_[np.ones(len(g)), np.zeros(len(g)), -x, y], np.c_[np.zeros(len(g)), np.ones(len(g)), y, x]]    # kayma, dönme, ölçek
        b, w = np.r_[g.dsatir, g.dsutun], np.ones(2 * len(g))
        for _ in range(12):
            k = np.linalg.lstsq(G * w[:, None], b * w, rcond=None)[0]
            e = b - G @ k
            w = 1 / np.sqrt(1 + (e / .25) ** 2)
        C = np.linalg.inv((G * w[:, None] ** 2).T @ G) * np.median(np.abs(e)) ** 2 * 2.2
        km = 8.0
        print(f"{s}: {len(g)} bölge, kayma kuzey-güney {k[0] * km:+.1f} km, doğu-batı {k[1] * km:+.1f} km, dönüklük {np.degrees(k[2]):+.3f} ± {np.degrees(np.sqrt(C[2, 2])):.3f} derece, "
              f"ölçek {100 * k[3]:+.2f} %, kalan ortanca {np.median(np.hypot(e[:len(g)], e[len(g):])) * km:.1f} km")


if __name__ == "__main__":
    main()
