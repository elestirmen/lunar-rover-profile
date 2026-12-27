"""Yol boyunca gerçek harita hatası (NAC eksi SLDEM) ile benzetimin yapay harita hatası: büyüklük ve dalga boyu.

nac_sinama.csv'deki yollar tohumlarından yeniden üretilir (yer başına ilk 12 yol).

    python kod/nac_harita_farki.py --cikti sonuclar/nac_harita_farki.csv
"""
import argparse

import numpy as np
import pandas as pd

import nac_sinama as n
import serit as s
from serit_calistir import dunya_tablosu

PENCERE = (16, 32, 80, 160)              # adım; 1, 2, 5, 10 km
GECIKME = (1, 2, 4, 8, 16)               # adım; 62,5 m ... 1 km


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=12, help="yer başına yol")
    p.add_argument("--tohum", type=int, default=90000)
    p.add_argument("--cikti", default="sonuclar/nac_harita_farki.csv")
    a = p.parse_args()
    dunya = dunya_tablosu("sonuclar/ilk_deneme.csv", "orta")["satir"]
    r = []
    for i, yer in enumerate(n.YER):
        for tohum in range(a.tohum, a.tohum + a.n):
            rng = np.random.default_rng([tohum, 100 + i])              # serit.deneme ile aynı sıra
            e = np.array(dunya[rng.integers(len(dunya))]["e"])
            durum = rng.bit_generator.state
            nac = n.yol_uret(rng, yer, e, 10, "nac")
            rng.bit_generator.state = durum
            harita = n.yol_uret(rng, yer, e, 10, "yapay")
            yapay = s.HARITA_HATASI * s._iliskili(rng, len(nac["z"]), s.HATA_BOYU / 1.1774, s.ADIM)
            for ad, f in (("gercek", nac["z"] - harita["z"]), ("yapay", yapay)):
                x = dict(yer=yer, tohum=tohum, kaynak=ad)
                for k in PENCERE:
                    m = len(f) // k
                    x[f"sapma_{k * s.ADIM / 1000:g}km_m"] = np.median(f[:m * k].reshape(m, k).std(1))
                f = f - f.mean()
                x.update({f"ozilinti_{k * s.ADIM:g}m": np.mean(f[:-k] * f[k:]) / np.mean(f * f) for k in GECIKME})
                r.append(x)
    t = pd.DataFrame(r)
    t.to_csv(a.cikti, index=False, float_format="%.4f")
    print(t.drop(columns=["yer", "tohum"]).groupby("kaynak").median().round(2).T.to_string())


if __name__ == "__main__":
    main()
