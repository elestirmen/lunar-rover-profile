"""Yol hatası 5 kat iken (hata_serit.csv) şeritte bulunamayan yerler: kusur veride mi, aramada mı?

Doğru yerde yol ölçeği de taranır (0,70-1,35), her ölçek aramanın kendi önseliyle cezalanır. Maliyet seçilen yanlış yerinkinden
düşükse ve yolun sonu 500 m içindeyse kusur aramanındır: kaba arama yolu tek ölçekle deniyor. Değilse yanlış yer gerçekten daha iyi
oturuyordur.

    python kod/hata_tani.py
"""
import multiprocessing

import numpy as np
import pandas as pd

import nac_sinama as n
import serit as s
from serit_calistir import dunya_tablosu

KAT = 5.0


def bir(a):
    tohum, yer, uz, maliyet, satir = a
    rng = np.random.default_rng([tohum, 100 + n.YER.index(yer)])                 # serit.deneme ile aynı sıra
    e = np.array(satir[rng.integers(len(satir))]["e"])
    y = n.yol_uret(rng, yer, e, n.KISA[-1], "nac")
    o = s.olc(rng, y, {"yol": KAT}, 0.0)
    son = int(uz * 1000 / s.ADIM / s.ORNEK)
    H, kose = s.harita_kes(y["lat"], y["lon"], 14000)
    en_iyi = (np.inf, 0, 0)
    for q in np.arange(.7, 1.3501, .005):                                        # ölçek oturtmada sabit tutulur (önsel 1e-5), cezası dışarıda
        J, _, bit = s.ince_oturt(H, kose, [y["lat"]], [y["lon"]], e, dict(o, a=o["a"] * q, b=o["b"] * q, m=o["m"] * q, oran_s=1e-5), son)
        J = J[0] + ((q - 1) / s.ORAN_SABIT) ** 2
        if J < en_iyi[0]:
            en_iyi = J, q, float(s.uzaklik((bit[0][0], bit[1][0]), tuple(z[son * s.ORNEK] for z in y["son"])))
    return dict(tohum=tohum, yer=yer, uzunluk_km=uz, secilen_maliyet=maliyet, dogru_yer_maliyeti=en_iyi[0], olcek=en_iyi[1], uzak_m=en_iyi[2])


def main():
    t = pd.read_csv("sonuclar/hata_serit.csv")
    t = t[(t.hata == "yol") & (t.kat == KAT) & t.uzunluk_km.isin([5, 10]) & t.serit_icinde & (t.hata_m >= 500)]
    satir = dunya_tablosu("sonuclar/uydu_dunya.csv", "orta")["satir"]
    with multiprocessing.get_context("spawn").Pool(20) as havuz:
        r = pd.DataFrame(havuz.map(bir, [(int(x.tohum), x.yer, int(x.uzunluk_km), x.maliyet, satir) for x in t.itertuples()], chunksize=1))
    r["arama_kusuru"] = (r.dogru_yer_maliyeti < r.secilen_maliyet) & (r.uzak_m < 500)
    r.to_csv("sonuclar/hata_tani.csv", index=False)
    print(r.groupby("uzunluk_km").agg(bulunamayan=("arama_kusuru", "size"), arama_kusuru=("arama_kusuru", "sum")).to_string())


if __name__ == "__main__":
    main()
