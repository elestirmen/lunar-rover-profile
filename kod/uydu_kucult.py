"""Uydu görüntülerini 8 km'lik (tepede) küçük dosyalara çevirir: veri/uydu/kucuk/<uydu>_<zaman>.npz.

Sınama (uydu_sinama.py) h5py'siz ortamda çalışsın ve her seferinde 5,8 GB okunmasın diye. Dünya'nın dışı sıfırdır; kenardaki
karelerde boş pikseller de ortalamaya sıfır olarak girer, disk içindeki tek tük boş pikseller komşularının ortalamasını alır.

    python kod/uydu_kucult.py
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import uydu_oku as u

KAT = 8
CIKTI = u.KLASOR / "kucuk"


def ad(uydu, zaman):
    return f"{uydu}_{zaman.replace(':', '')}.npz"


def cevir(a):
    uydu, zaman = a
    d = u.oku(uydu, zaman, 1)
    n = d.r.shape[0] // KAT
    r = d.r[:n * KAT, :n * KAT].reshape(n, KAT, n, KAT)
    dolu = np.isfinite(r).mean((1, 3))
    ort = np.where(np.isfinite(r), r, 0).mean((1, 3)) / np.maximum(dolu, 1e-9)
    x0, dx, y0, dy = d.x0 + d.dx * (KAT - 1) / 2, d.dx * KAT, d.y0 + d.dy * (KAT - 1) / 2, d.dy * KAT
    x, y = x0 + dx * np.arange(n), y0 + dy * np.arange(n)
    ic = np.hypot(x[None, :], y[:, None]) < np.arcsin(d.a / d.H) * .99
    r = np.where(dolu == 0, 0, np.where(ic, ort, ort * dolu))
    sn = np.interp(np.arange(n) * KAT + (KAT - 1) / 2, *u.tarama(uydu, zaman))             # her satırın tarama anı, s
    np.savez_compressed(CIKTI / ad(uydu, zaman), sn=sn.astype(np.float32), r=r.astype(np.float16), lon0=d.lon0, H=d.H, a=d.a, b=d.b, x0=x0, dx=dx, y0=y0, dy=dy, goes=d.goes)
    return uydu, zaman, float((dolu[ic] == 0).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--liste", default="sonuclar/uydu_adaylari.csv")
    p.add_argument("--surec", type=int, default=8)
    a = p.parse_args()
    CIKTI.mkdir(exist_ok=True)
    L = [(r["uydu"], r["zaman"]) for r in csv.DictReader(open(a.liste, encoding="utf-8")) if not (CIKTI / ad(r["uydu"], r["zaman"])).exists()]
    with ProcessPoolExecutor(a.surec) as h:
        R = list(h.map(cevir, L))
    bos = [r for r in R if r[2] > 0]
    print(len(R), "görüntü çevrildi; disk içinde boş kare olan:", [(r[0], r[1], round(100 * r[2], 2)) for r in bos])


if __name__ == "__main__":
    main()
