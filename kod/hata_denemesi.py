"""Araç hatalarının ayrı ayrı etkisi: uçtan uca denemenin (nac_sinama.py) aynı yollarında her seferinde tek bir hata değişir.

Hatalar (temel değer; sabit pay yol boyunca aynı, adım payı 62,5 m'de bir rastgele):

    yol    alınan yol: %2 sabit + %5 adım
    yon    Dünya'ya göre yön: 0,2 derece (+ eğimölçerin payı) sabit + 1 derece adım
    egim   sürerken yunuslama, yükseklik bundan toplanır: 0,05 derece sabit + 0,1 derece adım
    gok    Dünya'ya bakarken eğimölçer: 0,05 derece; şerit de aynı oranda genişler

Rastgele sayılar bütün katlarda aynı olduğu için sonuçlar yol yol eşlenir. Kat 1, uctan_uca.csv'nin aynısıdır.

    python kod/hata_denemesi.py --kat 0 2 3 5 --cikti sonuclar/hata_serit.csv
    python kod/hata_denemesi.py --kat 2 3 5 --bilinen --hata yol yon egim --cikti sonuclar/hata_serit_bilinen.csv
    python kod/hata_denemesi.py --kat 2 --benzetim --hata yol yon egim harita hepsi --n 200 --tohum 50000 --cikti sonuclar/hata_benzetim.csv
    python kod/hata_denemesi.py --hata tekerlek --kat 5 --iki-asama --cikti sonuclar/hata_iki_asama.csv

    python kod/hata_denemesi.py --hata yon_kayma --kat 1 3 --cikti sonuclar/hata_kayma.csv          (egim_iliski 0.1 0.3 ve yol_iliski 0.1 0.2 de)

    python kod/hata_denemesi.py --hata egim_iliski --kat 0.5 1 --cikti sonuclar/hata_egim_buyuk.csv
    python kod/hata_denemesi.py --hata yon_yuruyus --kat 1 3 5 --cikti sonuclar/hata_yuruyus.csv
    python kod/hata_denemesi.py --hata egim_sabit --kat 0.5 --cikti sonuclar/hata_egim_sabit.csv    (yokus 0.02 de: hata_yokus.csv)

yon_kayma, egim_iliski, yol_iliski, yon_yuruyus, egim_sabit, yokus: temel hatalara eklenen hatalar, kat burada büyüklüğün kendisidir (serit.olc).
--benzetim: yapay arazi (serit.py, serit.csv'nin yolları); harita hatası da değiştirilebilir. "hepsi" serit_hata2.csv'dir.
tekerlek: kamerasız araç; yol %10 (5 kat), yön 0,5 derece (2,5 kat), sürerken eğim 0,1 derece (2 kat). Katı hep 5 yazılır.

--bilinen: araç hatasının büyüklüğünü bilir, oturtmadaki önseller aynı katla genişler. Verilmezse arama hatanın büyüdüğünü bilmez.
"yol" için --bilinen kötü çalışır: önsel genişleyince ölçek küçülüp yükseklik farklarını bastırabilir.
"""
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import nac_sinama as n
import serit
from serit_calistir import dunya_tablosu

HATA = ("yol", "yon", "egim", "gok")
TEKERLEK = dict(yol=5.0, yon=2.5, egim=2.0)


def is_(tohum, yer, dunya, ad, kat, bilinen, genis):
    h = kat if ad == "hepsi" else dict(TEKERLEK if ad == "tekerlek" else {ad: kat}, bilinen=bilinen)
    r = serit.deneme(tohum, yer, dunya, h, genis=genis) if yer in serit.ARAZI else n.deneme(tohum, yer, dunya, "nac", n.KISA, h, genis=genis)
    return [dict(x, hata=ad, kat=kat) for x in r]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hata", nargs="+", default=list(HATA), choices=HATA + ("harita", "hepsi", "tekerlek") + serit.EK_HATA)
    p.add_argument("--kat", nargs="+", type=float, default=[0, 2, 3, 4])
    p.add_argument("--n", type=int, default=30, help="yer başına yol")
    p.add_argument("--tohum", type=int, default=120000)
    p.add_argument("--yer", nargs="+", default=n.YER, choices=n.YER, help="yalnız bu yerler (NAC)")
    p.add_argument("--bilinen", action="store_true")
    p.add_argument("--iki-asama", action="store_true", help="gerektiğinde geniş arama da yapılır")
    p.add_argument("--benzetim", action="store_true", help="NAC yerine yapay arazi; görüntü hataları ilk denemeden")
    p.add_argument("--dunya", default="sonuclar/uydu_dunya.csv")
    p.add_argument("--tasarim", default="sonuclar/ilk_deneme.csv")
    p.add_argument("--surec", type=int, default=18)
    p.add_argument("--cikti", default="sonuclar/hata_yeni.csv")
    a = p.parse_args()
    t0, dunya, satirlar = time.time(), dunya_tablosu(a.tasarim if a.benzetim else a.dunya, "orta", a.tasarim), []
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as havuz:
        isler = [havuz.submit(is_, t, y, dunya, h, k, a.bilinen, "gerekirse" if a.iki_asama else False)
                 for t in range(a.tohum, a.tohum + a.n) for y in (serit.ARAZI if a.benzetim else a.yer) for h in a.hata for k in a.kat]
        for i, f in enumerate(as_completed(isler), 1):
            satirlar += f.result()
            if i % 400 == 0 or i == len(isler):
                print(f"{i}/{len(isler)}  ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(satirlar).rename(columns=dict(arazi="yer")).sort_values(["hata", "kat", "yer", "yontem", "tohum", "uzunluk_km"]).to_csv(a.cikti, index=False)
    print("yazıldı:", a.cikti)


if __name__ == "__main__":  # Windows'ta çoklu süreç için şart
    main()
