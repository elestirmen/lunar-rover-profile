"""Gök gözlemi kesin sınır yerine olasılık olarak kullanılırsa dönüklük ne katar?

Kuşak ve şerit denemelerinde sınırın içindeki her yer eşit sayılır. Burada tek bir alan aranır (300 km'lik karenin, Dünya'nın
yüksekliğinden 3,5 sigma içinde kalan yerleri) ve her adayın maliyetine -2 ln(olasılık) eklenir:

    yukseklik   Dünya'nın yüksekliği, Gauss (eğimölçer hatası)
    donukluk    yükseklik + diskin dönüklüğü; hata dağılımı benzetim görüntülerine oturtulmuş Student t (ağır kuyruk kaba hataları karşılar)
    yildiz      yıldız kamerası: iki eksende yalnız eğimölçer hatası (yalnız alan denemesinde)

Yollar, ölçümler ve gök hataları alan denemesinin ve uçtan uca denemenin aynısıdır (yukseklik_denemesi.alan_kur, uctan_kur). İki karar
biçimi yazılır: "toplam" J + ceza, "log" n ln J + ceza (hatanın büyüklüğü bilinmiyorsa). Geliştirme yollarında (tohum 1000-1059)
"toplam" ortalamada biraz daha iyi çıktı (%69,9 ve %69,3 doğru), sonuçlar onunla verilir.

    python kod/olasilik_denemesi.py --tur alan --n 60 --tohum 1000 --cikti sonuclar/olasilik_gelistirme.csv
    python kod/olasilik_denemesi.py --tur alan --n 200 --cikti sonuclar/olasilik_alan.csv
    python kod/olasilik_denemesi.py --tur uctan --n 30 --cikti sonuclar/olasilik_uctan.csv
"""
import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

import alan_denemesi as ad
import nac_sinama as n
import serit as s
import yukseklik_denemesi as yd
from serit_calistir import dunya_tablosu

YARI = 3.5                               # aranan kuşağın yarısı, sigma
SIGMA_T = np.hypot(s.EGIMOLCER, 200 / s.RM)


def donukluk_dagilimi(csv="sonuclar/ilk_deneme.csv", kamera="orta"):
    """Benzetim görüntülerindeki dönüklük hatasına oturtulan t dağılımı: (serbestlik derecesi, ölçek radyan)."""
    d = pd.read_csv(csv)
    d = np.radians(d[(d.kamera == kamera) & (d.dunya_aydinligi < .95)].donme_hatasi_der)
    nu, _, olcek = stats.t.fit(d, floc=0)
    return float(nu), float(olcek)


def ara(k, uzunluk, dagilim, ortak, turler):
    yol, o, e, (ol, ob) = k["yol"], k["o"], k["e"], k["kare"][300]
    y = s.GENIS_KM * 500 / s.RM
    yb, a = y / np.cos(ol), s.ARAMA_ADIMI * s.PIKSEL_M / s.RM
    u, v = s.kutupsal(e)
    c = s.birim(yol["lat"], yol["lon"])
    fi = np.arctan2(c @ v, c @ u)
    kose_ = s.birim(*(q.ravel() for q in np.meshgrid(np.linspace(ol - y, ol + y, 61), np.linspace(ob - yb, ob + yb, 61))))
    orta = s.birim(ol, ob)
    f0 = np.arctan2(orta @ v, orta @ u)
    f = (np.arctan2(kose_ @ v, kose_ @ u) - f0 + np.pi) % (2 * np.pi) - np.pi
    kesit = {uz: int(round(uz * 1000 / s.ADIM / s.ORNEK)) for uz in uzunluk}
    H, kose = s.harita_kes(ol, ob, y * s.RM * 1.08 + uzunluk[-1] * 1100 + 1000)
    satir = []
    for tur in turler:
        teta_o = yol["teta"] + (k["h_yildiz"] if tur == "yildiz" else k["ht"])
        fi_o = fi + (k["hf_yildiz"] if tur == "yildiz" else k["hf"])
        es = s.EGIMOLCER / np.sin(teta_o)

        def ceza(teta, f_):
            z = ((teta - teta_o) / SIGMA_T) ** 2
            df = (f_ - fi_o + np.pi) % (2 * np.pi) - np.pi
            if tur == "donukluk":
                nu, olcek = dagilim
                z = z + (nu + 1) * np.log1p((df / np.hypot(olcek, es)) ** 2 / nu)
            return z + (df / es) ** 2 if tur == "yildiz" else z

        T, F = np.meshgrid(teta_o + np.arange(-YARI * SIGMA_T, YARI * SIGMA_T + a, a), f0 + np.arange(f.min(), f.max() + a / np.sin(teta_o), a / np.sin(teta_o)), indexing="ij")
        P = np.cos(T)[..., None] * e + np.sin(T)[..., None] * (np.cos(F)[..., None] * u + np.sin(F)[..., None] * v)
        la, lo = np.arcsin(P[..., 2]), np.arctan2(P[..., 1], P[..., 0])
        ic = (np.abs(la - ol) < y) & (np.abs(lo - ob) < yb)
        j = ic.any(0)
        la, lo, ic, ek = la[:, j], lo[:, j], ic[:, j], np.float32(ceza(T[:, j], F[:, j]) * s.SIGMA ** 2)
        adaylar, sure = s.kaba_ara(H, kose, la, lo, e, o, kesit, maske=ic, ek=ek)
        for uz, son in kesit.items():
            x, gercek = adaylar[uz], tuple(q[son * s.ORNEK] for q in yol["son"])
            J, bas, bit = s.ince_oturt(H, kose, x[:, 0], x[:, 1], e, o, son)
            b = s.birim(*bas)
            C = ceza(np.arccos(np.clip(b @ e, -1, 1)), np.arctan2(b @ v, b @ u))
            for karar, z in (("toplam", J + C), ("log", (son + 1) * np.log(J) + C)):
                i = int(np.argmin(z))
                satir.append(dict(ortak, yontem=tur, karar=karar, uzunluk_km=uz, maliyet=float(J[i]), ceza=float(C[i]), sure_s=sure[uz],
                                  hata_m=float(s.uzaklik((bit[0][i], bit[1][i]), gercek))))
    return satir


def alan(tohum, arazi, gok, dagilim):
    return ara(yd.alan_kur(tohum, arazi, gok), ad.UZUNLUK_KM, dagilim, dict(arazi=arazi, tohum=tohum), ("yukseklik", "donukluk", "yildiz"))


def uctan(tohum, yer, dunya, dagilim, uz=n.KISA):
    return ara(yd.uctan_kur(tohum, yer, dunya, uz), uz, dagilim, dict(yer=yer, tohum=tohum), ("yukseklik", "donukluk"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tur", choices=("alan", "uctan"), required=True)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--tohum", type=int, default=None)
    p.add_argument("--yer", nargs="+", default=n.YER, choices=n.YER, help="yalnız bu yerler (uctan)")
    p.add_argument("--surec", type=int, default=10)
    p.add_argument("--cikti", required=True)
    a = p.parse_args()
    t0, dag = time.time(), donukluk_dagilimi()
    print(f"dönüklük hatası: t dağılımı, serbestlik {dag[0]:.2f}, ölçek {np.degrees(dag[1]):.3f} derece", flush=True)
    if a.tur == "alan":
        g, f, t1, yer = ad.gok_tablosu("sonuclar/ilk_deneme.csv", "orta"), alan, a.tohum or 70000, list(s.ARAZI)
    else:
        g, f, t1, yer = dunya_tablosu("sonuclar/uydu_dunya.csv", "orta", "sonuclar/ilk_deneme.csv"), uctan, a.tohum or 120000, a.yer
    isler = [(t, y, g, dag) for t in range(t1, t1 + a.n) for y in yer]
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as h:
        R = [x for r in h.map(f, *zip(*isler), chunksize=1) for x in r]
    pd.DataFrame(R).to_csv(a.cikti, index=False)
    print(f"{len(isler)} yol, {time.time() - t0:.0f} s, yazıldı: {a.cikti}")


if __name__ == "__main__":
    main()
