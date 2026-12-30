"""Benzetim arazilerinin pürüzü, NAC yerleriyle aynı tanımla (nac_sec.py): 5 km'lik yolda haritanın doğrudan sapması, ortanca.

Yollar alan denemesinin (sonuclar/alan.csv) yollarıdır.

    python kod/arazi_puruzu.py        sonuclar/arazi_puruzu.csv
"""
import multiprocessing

import numpy as np
import pandas as pd

import alan_denemesi as ad
import serit as s
import yukseklik_denemesi as yd


def bir(a):
    tohum, arazi, gok = a
    z = yd.alan_kur(tohum, arazi, gok)["yol"]["z"][:int(5000 / s.ADIM) + 1]
    k = np.arange(len(z))
    return dict(arazi=arazi, tohum=tohum, puruz_m=float(np.std(z - np.polyval(np.polyfit(k, z, 1), k))))


def main():
    g = ad.gok_tablosu("sonuclar/ilk_deneme.csv", "orta")
    with multiprocessing.get_context("spawn").Pool(16) as h:
        t = pd.DataFrame(h.map(bir, [(t, ar, g) for t in range(70000, 70200) for ar in s.ARAZI], chunksize=4))
    t.sort_values(["arazi", "tohum"]).to_csv("sonuclar/arazi_puruzu.csv", index=False)
    print(t.groupby("arazi").puruz_m.quantile([.1, .25, .5, .75, .9]).unstack().round(1).to_string())


if __name__ == "__main__":
    main()
