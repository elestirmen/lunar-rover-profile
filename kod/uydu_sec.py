"""Gerçek bulut sınaması için yer sabit uydu görüntüsü adayları. Görüntü indirmez, yalnız arşiv listesini okur.

Üç uydu, 2021 yılından rastgele zamanlar, mavi bant (0,47 µm, 1 km). Uydu Dünya'ya hep aynı boylamdan baktığı için gün
boyunca bütün evreler görünür; benzetimdeki gibi aydınlığı %3-95 olanlar alınır.

    python kod/uydu_sec.py --n 40 --tohum 110000 --cikti sonuclar/uydu_adaylari.csv
"""
import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.request import urlopen

import numpy as np
import pandas as pd

import benzetim as b

UYDU = {"GOES-16": ("noaa-goes16", -75.2), "GOES-17": ("noaa-goes17", -137.2), "Himawari-8": ("noaa-himawari8", 140.7)}
YARICAP = 42164.0                        # uydunun Dünya merkezine uzaklığı, km


def onek(uydu, t):
    if uydu.startswith("GOES"):
        return f"ABI-L1b-RadF/{t:%Y/%j/%H}/OR_ABI-L1b-RadF-M6C01_G{uydu[-2:]}_s{t:%Y%j%H%M}"
    return f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/HS_H08_{t:%Y%m%d_%H%M}_B01_"


def liste(uydu, t):
    with urlopen(f"https://{UYDU[uydu][0]}.s3.amazonaws.com/?list-type=2&prefix={onek(uydu, t)}", timeout=60) as y:
        return [(a, int(z)) for a, z in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", y.read().decode())]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=40, help="uydu başına görüntü")
    p.add_argument("--tohum", type=int, default=110000)
    p.add_argument("--cikti", default="sonuclar/uydu_adaylari.csv")
    a = p.parse_args()
    b.hazirla()
    satir = []
    for i, (uydu, (_, boylam)) in enumerate(UYDU.items()):
        rng = np.random.default_rng([a.tohum, i])
        u = np.array([np.cos(np.radians(boylam)), np.sin(np.radians(boylam)), 0.0])
        aday = []
        while len(aday) < a.n + 15:                          # fazlası eksik dosyaların yerine
            t = datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=10 * int(rng.integers(365 * 144)))
            rE, rS, _, RE = b.geometri(b._S["ts"].from_datetime(t).tdb)
            isik = (1 + u @ (RE @ ((rS - rE) / np.linalg.norm(rS - rE)))) / 2
            if .03 <= isik <= .95:
                aday.append((t, isik))
        with ThreadPoolExecutor(4) as h:
            L = list(h.map(lambda x: liste(uydu, x[0]), aday))
        tam = [(t, k, d) for (t, k), d in zip(aday, L) if len(d) == (10 if uydu.startswith("Him") else 1)][: a.n]
        satir += [dict(uydu=uydu, zaman=f"{t:%Y-%m-%dT%H:%MZ}", aydinlik=k, dosya=len(d), MB=sum(z for _, z in d) / 1e6,
                       ilk_dosya=d[0][0]) for t, k, d in tam]
    t = pd.DataFrame(satir)
    t.to_csv(a.cikti, index=False, float_format="%.4f")
    print(t.groupby("uydu").agg(goruntu=("MB", "size"), MB_toplam=("MB", "sum"), MB_en_cok=("MB", "max"),
                                aydinlik_en_az=("aydinlik", "min"), aydinlik_ortanca=("aydinlik", "median"),
                                aydinlik_en_cok=("aydinlik", "max")).round(2).to_string())
    print(f"toplam {len(t)} görüntü, {t.MB.sum() / 1000:.2f} GB")


if __name__ == "__main__":
    main()
