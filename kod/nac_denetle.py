"""İndirilen NAC modellerinin denetimi: içinde boşluk var mı, SLDEM ile aynı yere oturuyor mu?

MD5 denetimi indirirken yapılır (nac_indir.py). Boşluk, modelin dış sınırının içinde kalan boş piksellerin payıdır. Fark,
SLDEM ızgarasına ortalanmış NAC eksi SLDEM; yatay kayma, farkın eğime göre doğrusal çözümünden bulunur.

    python kod/nac_denetle.py --cikti sonuclar/nac_denetim.csv
"""
import argparse
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy.ndimage import binary_erosion, binary_fill_holes

import serit as s

KLASOR = s.KARO.parent / "nac"
AYLONLAT = f"+proj=longlat +R={s.RM:.0f} +no_defs"


def olc(yol):
    with rasterio.open(yol) as d:
        z = d.read(1)
        gecer = (z != d.nodata) & np.isfinite(z) & (np.abs(z) < 2e4)
        seyrek = gecer[::5, ::5]
        dolu = binary_fill_holes(seyrek)
        kenar = transform_bounds(d.crs, AYLONLAT, *d.bounds, densify_pts=21)
        karo = "kuzey" if kenar[1] > 0 else "guney"
        dosya, ust = s.KARO.parent / s.KAROLAR[karo][0][0], s.KAROLAR[karo][1] / s.D2R
        r0, r1 = int((ust - kenar[3]) * s.PPD) - 4, int((ust - kenar[1]) * s.PPD) + 5
        c0, c1 = int(kenar[0] * s.PPD) - 4, int(kenar[2] * s.PPD) + 5
        N = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
        reproject(np.where(gecer, z, np.nan), N, src_transform=d.transform, src_crs=d.crs, src_nodata=np.nan,
                  dst_transform=from_origin(c0 / s.PPD, ust - r0 / s.PPD, 1 / s.PPD, 1 / s.PPD), dst_crs=AYLONLAT,
                  dst_nodata=np.nan, resampling=Resampling.average, num_threads=2)
    H = np.memmap(dosya, "<f4", "r", shape=(s.KARO_SATIR, s.SUTUN))[r0:r1, c0:c1] * np.float32(1000)
    m = binary_erosion(np.isfinite(N), iterations=3)
    kc = math.cos(math.radians(ust - (r0 + r1) / 2 / s.PPD))
    gy, gx = np.gradient(H, s.PIKSEL_M)              # satır güneye artar
    y, x = np.mgrid[:H.shape[0], :H.shape[1]] / 1000
    f = (N - H)[m]
    G = np.c_[np.ones(m.sum()), x[m], y[m], gx[m] / kc, gy[m]]
    k = np.linalg.lstsq(G, f, rcond=None)[0]
    kalan = f - G @ k
    return dict(ad=yol.stem.replace("NAC_DTM_", ""), en_az_m=float(z[gecer].min()), en_cok_m=float(z[gecer].max()),
                bosluk_yuzde=100 * (1 - seyrek.sum() / dolu.sum()), bagdasim=float(np.corrcoef(N[m], H[m])[0, 1]),
                fark_ortanca_m=float(np.median(f)), fark_std_m=float(f.std()),
                kayma_dogu_m=-float(k[3]), kayma_kuzey_m=float(k[4]), kalan_std_m=float(kalan.std()),
                kalan_mad_m=float(1.4826 * np.median(np.abs(kalan - np.median(kalan)))))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--cikti", default="sonuclar/nac_denetim.csv")
    a = a.parse_args()
    yollar = sorted(KLASOR.glob("NAC_DTM_*.TIF"))
    with ThreadPoolExecutor(3) as h:
        t = pd.DataFrame(h.map(olc, yollar))
    t.to_csv(a.cikti, index=False, float_format="%.3f")
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
