"""SLDEM2015'in gerçek araziden farkı: aynı yerlerin LROC NAC stereo modelleriyle ölçülür.

veri/harita_hatasi altındaki 4 km'lik pencereleri okur (20 m ızgara). Her yerde iki model önce
yatayda oturtulur, sonra SLDEM değişen miktarda yumuşatılıp NAC ile farkına bakılır. Çıktı serit.py'deki
HARITA_YUMUSATMA, HARITA_HATASI ve HATA_BOYU sabitlerinin kaynağıdır.

    python kod/harita_hatasi.py --cikti sonuclar/harita_hatasi.csv
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

VERI = Path(__file__).parent.parent / "veri" / "harita_hatasi"
PX, KENAR = 20.0, 4000.0
YUMUSATMA = (0, 40, 60, 80, 100, 120, 160)       # Gauss sigması, m


def sldem_penceresi(lat, lon):
    lon = (lon + 180) % 360 - 180
    k = dict(lat=round(lat, 5), lon=round(lon, 5), kenar=KENAR, px=PX)
    ad = hashlib.sha1(json.dumps(k, sort_keys=True).encode()).hexdigest()[:16]
    yol = VERI / "pencere" / f"sldem_{ad}.npz"
    return np.load(yol)["z"].astype(float) if yol.exists() else None


def duzlem_at(e):
    """Sabit farkı ve eğikliği çıkarır; ikisi de aramada ayrıca kestiriliyor."""
    y, x = np.mgrid[: e.shape[0], : e.shape[1]]
    m = np.isfinite(e)
    G = np.c_[np.ones(m.sum()), x[m], y[m]]
    k = np.linalg.lstsq(G, e[m], rcond=None)[0]
    return e - (k[0] + k[1] * x + k[2] * y)


def oturt(s, n):
    """SLDEM'i NAC'a yatayda oturtan kayma (piksel)."""
    yy, xx = np.mgrid[15:185, 15:185].astype(float)

    def f(d):
        e = n[15:185, 15:185] - map_coordinates(s, [yy + d[0], xx + d[1]], order=1)
        return np.nanvar(duzlem_at(e))
    b = np.array(min((f((i, j)), i, j) for i in range(-10, 11, 5) for j in range(-10, 11, 5))[1:], float)
    ucgen = b + np.array([[0, 0], [2, 0], [0, 2]])   # sıfırdan başlayınca varsayılan ilk adım çok küçük kalıyor
    return minimize(f, b, method="Nelder-Mead", options=dict(xatol=.02, fatol=1e-4, initial_simplex=ucgen)).x


def baginti_boyu(e):
    """Farkın özilintisinin 0,5'e indiği uzaklık (m), satır ve sütun ortalaması."""
    r = []
    for a in (e, e.T):
        a = a - np.nanmean(a)
        c = [np.nanmean(a[:, : a.shape[1] - k] * a[:, k:]) for k in range(60)]
        c = np.array(c) / c[0]
        k = int(np.argmax(c < .5))
        r.append((k - 1 + (c[k - 1] - .5) / (c[k - 1] - c[k])) * PX)
    return float(np.mean(r))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cikti", default="sonuclar/harita_hatasi.csv")
    a = p.parse_args()
    satir = []
    for yol in sorted((VERI / "nac").glob("*.npz")):
        d = np.load(yol)
        n, s = d["z"].astype(float), sldem_penceresi(float(d["la"]), float(d["lo"]))
        if s is None or np.isfinite(n).mean() < .8 or not np.isfinite(s).all():
            continue
        k = oturt(s, n)
        yy, xx = np.mgrid[15:185, 15:185].astype(float)
        N = n[15:185, 15:185]
        r = dict(yer=yol.stem, kayma_m=float(np.hypot(*k) * PX), engebe_std_m=float(np.nanstd(duzlem_at(N))))
        for g in YUMUSATMA:
            S = map_coordinates(gaussian_filter(s, g / PX) if g else s, [yy + k[0], xx + k[1]], order=1)
            e = duzlem_at(N - S)
            r[f"fark_{g}"], r[f"boy_{g}"] = float(np.nanstd(e)), baginti_boyu(e)
        satir.append(r)
    t = pd.DataFrame(satir)
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.cikti, index=False)
    print(t[["yer", "kayma_m", "engebe_std_m", "fark_0", "fark_80", "fark_120", "boy_80"]].round(1).to_string(index=False))
    print(f"\n{len(t)} yerin ortancası (m):")
    for g in YUMUSATMA:
        print(f"  yumuşatma {g:3d}: fark std {t[f'fark_{g}'].median():.2f}   özilinti yarı boyu {t[f'boy_{g}'].median():.0f}")
    print("fark ile engebe bağıntısı (yumuşatma 80):", round(float(t.fark_80.corr(t.engebe_std_m, method="spearman")), 2))


if __name__ == "__main__":
    main()
