"""Monte Carlo: çok çekirdekte rastgele yer ve tarih denemeleri.

Örnek:
    python kod/calistir.py --kamera genis orta --n 300
    python kod/calistir.py --kamera dar --n 2000 --tohum 50000 --cikti sonuclar/dar_2000.csv
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import benzetim


def _is(a):
    return benzetim.deneme(*a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kamera", nargs="+", default=["genis", "orta", "dar"], choices=list(benzetim.KAMERALAR))
    p.add_argument("--n", type=int, default=300, help="kamera başına deneme")
    p.add_argument("--tohum", type=int, default=20000, help="ilk rastgele tohum")
    p.add_argument("--surec", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="paralel süreç sayısı")
    p.add_argument("--bulutsuz", action="store_true", help="sağlama: bulut ve gürültü yok")
    p.add_argument("--cikti", default="sonuclar/yeni_sonuclar.csv")
    a = p.parse_args()

    satirlar, t0 = [], time.time()
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as havuz:
        for kam in a.kamera:
            isler = [(s, kam, not a.bulutsuz, 0.0 if a.bulutsuz else 0.01) for s in range(a.tohum, a.tohum + a.n)]
            for i, r in enumerate(havuz.map(_is, isler, chunksize=4), 1):
                satirlar.append(r)
                if i % 50 == 0 or i == a.n:
                    print(f"{kam}: {i}/{a.n}  ({time.time() - t0:.0f} s)", flush=True)
    yol = Path(a.cikti)
    yol.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(satirlar).to_csv(yol, index=False)
    print("yazıldı:", yol)


if __name__ == "__main__":  # Windows'ta çoklu süreç için şart
    main()
