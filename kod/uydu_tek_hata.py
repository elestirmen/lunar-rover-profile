"""Gerçek görüntülerdeki tek büyük dönüklük hatası bulutlardan mı, eşleştirmeden mi? Aynı görüntü başka dönüklük, kayma ve gürültüyle yinelenir.

    python kod/uydu_tek_hata.py        sonuclar/uydu_tek_hata.csv
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import uydu_sinama as us


def _is(a):
    return us.deneme(*a)


if __name__ == "__main__":
    t = pd.read_csv("sonuclar/uydu_sinama.csv")
    t = t[(t.kaynak == "gercek") & (t.kamera == "orta") & t.gorunen_aydinlik.between(.03, .95)]
    r = t.loc[t.donme_hatasi_der.abs().idxmax()]
    k = pd.read_csv("sonuclar/uydu_adaylari.csv")
    i = int(k.index[(k.uydu == r.uydu) & (k.zaman == r.zaman)][0])
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as h:
        R = pd.DataFrame(h.map(_is, [(i, r.uydu, r.zaman, "sinama", "orta", "gercek", n) for n in range(25)]))
    R.to_csv("sonuclar/uydu_tek_hata.csv", index=False, float_format="%.6f")
    d = R.donme_hatasi_der
    print(r.uydu, r.zaman, f"görünen aydınlık {r.gorunen_aydinlik:.3f}; ilk deneme {d[0]:.2f}, öteki 24: {d[1:].min():.2f} ... {d[1:].max():.2f}, en büyük mutlak {np.abs(d[1:]).max():.2f}")
