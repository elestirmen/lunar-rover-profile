"""Şerit testi: çok çekirdekte rastgele yer ve yol denemeleri.

Örnek:
    python kod/serit_calistir.py --n 8 --tohum 100 --hatasiz --cikti sonuclar/serit_saglama.csv
    python kod/serit_calistir.py --n 300 --tohum 50000 --cikti sonuclar/serit.csv
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import serit


def dunya_tablosu(csv, kamera, tasarim=None):
    """Görüntü hataları (ilk deneme ya da uydu_cozumle.py --tablo) ve o tarihlerde Dünya'nın tam altındaki nokta (Ay'a bağlı eksenler).

    Şeridin yarı boyu bu hataların KAPSAMA'lık değeridir; tasarim verilirse o dosyadan alınır (gerçek görüntü sınamasında
    şerit benzetime göre tasarlanır, gerçek hatalar yalnız yerini kaydırır).
    """
    import benzetim
    benzetim.hazirla()
    d = pd.read_csv(csv)
    d = d[(d.kamera == kamera) & (d.dunya_aydinligi < .95)]
    satir = []
    for r in d.itertuples():
        rE, _, RMi, _ = benzetim.geometri(r.jd_tdb)
        e = RMi @ rE
        satir.append(dict(e=tuple(e / np.linalg.norm(e)), donme=np.radians(r.donme_hatasi_der), dar_km=r.hata_dunya_yonu_km))
    if tasarim:
        d = pd.read_csv(tasarim)
        d = d[(d.kamera == kamera) & (d.dunya_aydinligi < .95)]
    return dict(satir=satir, donme_ust=float(np.radians(d.donme_hatasi_der.abs().quantile(serit.KAPSAMA))))


def _is(a):
    return serit.deneme(*a[0], **a[1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arazi", nargs="+", default=list(serit.ARAZI), choices=list(serit.ARAZI))
    p.add_argument("--n", type=int, default=300, help="arazi türü başına deneme")
    p.add_argument("--tohum", type=int, default=50000, help="ilk rastgele tohum")
    p.add_argument("--kamera", default="orta", help="şeridi veren kamera (ilk denemedeki adı)")
    p.add_argument("--dunya", default="sonuclar/ilk_deneme.csv", help="görüntü hatalarının alındığı dosya")
    p.add_argument("--surec", type=int, default=min(12, max(1, (os.cpu_count() or 2) - 1)))
    p.add_argument("--hatasiz", action="store_true", help="sağlama: harita, odometri ve eğim hatası yok")
    p.add_argument("--hata", type=float, default=1.0, help="bütün araç ve harita hatalarının çarpanı")
    p.add_argument("--harita-hatasi", type=float, default=serit.HARITA_HATASI, help="haritanın araziden farkı, m")
    p.add_argument("--yalniz-serit", action="store_true", help="geniş arama yapılmaz")
    p.add_argument("--aday", type=int, default=serit.ADAY, help="ince oturtmaya giren aday sayısı")
    p.add_argument("--cikti", default="sonuclar/serit_yeni.csv")
    a = p.parse_args()

    t0 = time.time()
    dunya = dunya_tablosu(a.dunya, a.kamera)
    ek = dict(hata=0.0 if a.hatasiz else a.hata, harita_hatasi=a.harita_hatasi, genis=not a.yalniz_serit, aday=a.aday)
    satirlar = []
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as havuz:
        isler = [havuz.submit(_is, ((s, ar, dunya), ek)) for s in range(a.tohum, a.tohum + a.n) for ar in a.arazi]
        for i, f in enumerate(as_completed(isler), 1):
            satirlar += f.result()
            if i % 50 == 0 or i == len(isler):
                print(f"{i}/{len(isler)}  ({time.time() - t0:.0f} s)", flush=True)
    t = pd.DataFrame(satirlar).sort_values(["arazi", "yontem", "tohum", "uzunluk_km"])
    yol = Path(a.cikti)
    yol.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(yol, index=False)
    print("yazıldı:", yol)


if __name__ == "__main__":  # Windows'ta çoklu süreç için şart
    main()
