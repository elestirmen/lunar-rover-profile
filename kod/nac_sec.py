"""Gerçek arazi sınaması için NAC yükseklik modeli adayları. Model indirmez: yalnız dizini, dosya boyutunu ve başlığını okur.

LROC'un dizininden SLDEM karosunun içindeki modeller alınır. Üst üste binenler bir yer sayılır ve her yerden en geniş
model seçilir. Sürülebilirlik, serit.py'deki kurallarla (62,5 m adım, en çok 15 derece) SLDEM üstünde rastgele yollarla
sayılır; yol modelin sınırından taşmamalı. geopandas ve rasterio ister (requirements-data.txt).

    python kod/nac_sec.py --cikti sonuclar/nac_adaylari.csv
    python kod/nac_sec.py --karo kuzey --tur deniz --aralik 60 --cikti sonuclar/nac_adaylari_kuzey.csv

İkinci satır, ilk on yerin sonuçlarından sonra eklenen deniz yerleridir. Kural hiçbir eşleme yapılmadan önce kondu: EN_AZ_YOL'dan çok
sürülebilir 10 km'lik yolu olan bütün deniz modelleri; merkezleri 60 km'den yakın olanlardan yalnız en genişi ("secildi" sütunu).
"""
import argparse
import io
import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import map_coordinates
from shapely import make_valid
from shapely.affinity import affine_transform, rotate
from shapely.geometry import LineString, box

import serit as s

LROC = "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/"
DIZIN = LROC + "EXTRAS/SHAPEFILE/NAC_DTMS/NAC_DTMS_180.ZIP"
MODEL = LROC + "DATA/SDP/NAC_DTM/{0}/NAC_DTM_{0}.TIF"
KM = math.pi * s.RM / 180e3              # bir derece enlem, km
YOL_KM, DENEME = (5, 10, 20), 4000
EN_AZ_YOL = 20                           # DENEME yoldan en az bu kadarı 10 km sürülebilir olmalı (ilk on yerin en düşüğü 21)


def yerel(p):
    """Poligonu kendi merkezine göre km'ye çevirir."""
    k = math.cos(math.radians(p.centroid.y))
    return affine_transform(p, [KM * k, 0, 0, KM, -p.centroid.x * KM * k, -p.centroid.y * KM])


def en_uzun_yol(p):
    """Modelin içine, kenardan 100 m içeride sığan en uzun düz yol, km."""
    q, e = yerel(p).buffer(-.1), 0.0
    for a in range(0, 180, 3):
        r = rotate(q, a, origin=(0, 0))
        x0, y0, x1, y1 = r.bounds
        for x in np.arange(x0 + .05, x1, .4):
            k = r.intersection(LineString([(x, y0 - 1), (x, y1 + 1)]))
            e = max([e] + [t.length for t in getattr(k, "geoms", [k])])
    return e


def surulebilir(p, tohum=80000):
    """Rastgele yollardan modele sığanların ve bunlardan sürülebilir olanların sayısı, uzunluk başına."""
    rng = np.random.default_rng(tohum)
    x0, y0, x1, y1 = p.bounds
    ust = s.UST / s.D2R
    r0, c0 = int((ust - y1) * s.PPD) - 8, int(x0 * s.PPD) - 8
    r1, c1 = int((ust - y0) * s.PPD) + 8, int(x1 * s.PPD) + 8
    H = s.kes(r0, r1, c0, c1)
    H = s.cv2.GaussianBlur(H, (0, 0), s.HARITA_YUMUSATMA / s.PIKSEL_M)
    ic = rasterize([p], H.shape, transform=from_origin(c0 / s.PPD, ust - r0 / s.PPD, 1 / s.PPD, 1 / s.PPD))
    R, C = np.nonzero(ic)
    n = int(YOL_KM[-1] * 1000 / s.ADIM)
    sigan, uygun, engebe = dict.fromkeys(YOL_KM, 0), dict.fromkeys(YOL_KM, 0), []
    for _ in range(DENEME):
        i = rng.integers(len(R))
        yon = rng.uniform(0, 2 * np.pi) + 30 * s.D2R * s._iliskili(rng, n, 3000.0, s.ADIM)
        kc = math.cos((ust - (r0 + R[i]) / s.PPD) * s.D2R)
        r = R[i] - np.r_[0, np.cumsum(np.cos(yon))] * s.ADIM / s.PIKSEL_M
        c = C[i] + np.r_[0, np.cumsum(np.sin(yon))] * s.ADIM / s.PIKSEL_M / kc
        icinde = map_coordinates(ic, [r, c], order=0, mode="constant") > 0
        z = map_coordinates(H, [r, c], order=1, mode="nearest")
        dik = np.abs(np.diff(z)) / s.ADIM >= s.EN_DIK
        for L in YOL_KM:
            k = int(L * 1000 / s.ADIM)
            if icinde[:k + 1].all():
                sigan[L] += 1
                if not dik[:k].any():
                    uygun[L] += 1
                    if L == 5:
                        t = np.arange(k + 1)
                        engebe.append(np.std(z[:k + 1] - np.polyval(np.polyfit(t, z[:k + 1], 1), t)))
    return sigan, uygun, float(np.median(engebe)) if engebe else np.nan


def sec(t, aralik_km):
    """Geniş modelden başlayarak, daha önce seçilenlere aralik_km'den yakın olmayan yerler."""
    k = []
    for _, x in t[t.uygun_10 >= EN_AZ_YOL].sort_values("alan_km2", ascending=False).iterrows():
        yer = np.radians([x.enlem, x.boylam])
        if all(s.uzaklik(yer, y) >= aralik_km * 1000 for _, y in k):
            k.append((x.ad, yer))
    return t.assign(secildi=t.ad.isin([a for a, _ in k]).astype(int))


def dosya(ad):
    """Dosya boyutu (bayt) ve başlıktan ızgara: hiçbir yükseklik değeri okunmaz."""
    with urlopen(Request(MODEL.format(ad), method="HEAD"), timeout=60) as y:
        bayt = int(y.headers["Content-Length"])
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open("/vsicurl/" + MODEL.format(ad)) as d:
        return dict(MB=bayt / 1e6, satir=d.height, sutun=d.width, px_m=d.res[0], veri_turu=d.dtypes[0], bos=d.nodata)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dizin", default=DIZIN)
    a.add_argument("--cikti", default="sonuclar/nac_adaylari.csv")
    a.add_argument("--karo", default="guney", choices=list(s.KAROLAR))
    a.add_argument("--aralik", type=float, default=0, help="yerler arasında en az uzaklık, km")
    a.add_argument("--tur", default=None, choices=("deniz", "yayla"), help="yalnız bu tür")
    a = a.parse_args()
    s.karo_sec(a.karo)
    ust = round(s.UST / s.D2R)
    warnings.filterwarnings("ignore")
    # uzantı büyük harfli olduğu için GDAL zip'i adresten tanımıyor; bellekte açılır
    g = gpd.read_file(io.BytesIO(urlopen(a.dizin, timeout=90).read()))
    print(f"dizinde {len(g)} model")
    g["geometry"] = g.geometry.apply(make_valid)
    g = g[g.within(box(0, ust - 30, 45, ust))].reset_index(drop=True)
    g["alan_km2"] = [yerel(p).area for p in g.geometry]
    grup = list(range(len(g)))                       # üst üste binenler aynı yer
    for i in range(len(g)):
        for j in range(i):
            if g.geometry[i].intersects(g.geometry[j]):
                grup = [grup[j] if x == grup[i] else x for x in grup]
    g["yer"] = grup
    print(f"karonun içinde {len(g)} model, {g.yer.nunique()} ayrı yer")
    g = g.loc[g.groupby("yer").alan_km2.idxmax()]
    if a.tur:
        g = g[g.features.str.contains("Mare") == (a.tur == "deniz")]
    with ThreadPoolExecutor(3) as h:
        D = list(h.map(dosya, g.DTM_NAME))
    satir = []
    for (_, m), d in zip(g.iterrows(), D):
        sigan, uygun, engebe = surulebilir(m.geometry)
        x0, y0, x1, y1 = m.geometry.bounds
        satir.append(dict(ad=m.DTM_NAME, enlem=m.geometry.centroid.y, boylam=m.geometry.centroid.x,
                          tur="deniz" if "Mare" in m.features else "yayla", alan_km2=m.alan_km2,
                          duz_yol_km=en_uzun_yol(m.geometry), karo_payi_derece=min(x0, 45 - x1, y0 - ust + 30, ust - y1),
                          engebe_m=engebe, **{f"sigan_{L}": sigan[L] for L in YOL_KM},
                          **{f"uygun_{L}": uygun[L] for L in YOL_KM},
                          dusey_hata_m=m.relat_le, lola_rms_m=m.lola_rms, bitis=m.completion, **d))
    t = pd.DataFrame(satir).sort_values(["tur", "ad"])
    if a.aralik:
        t = sec(t, a.aralik)
    t.to_csv(a.cikti, index=False, float_format="%.3f")
    pd.set_option("display.width", 260, "display.max_columns", 40)
    print(t.round(2).to_string(index=False))
    print(f"toplam {t.MB.sum() / 1000:.2f} GB")


if __name__ == "__main__":
    main()
