"""Gerçek arazi sınaması: aracın yükseklik profili NAC modelinden gelir, konumu SLDEM2015'te aranır.

serit.py'nin araması ve ayarları olduğu gibi kullanılır. Her yol iki kez aranır; yer, tarih ve araç hataları aynıdır:

    nac    profil NAC modelinden; harita hatası gerçek
    yapay  profil SLDEM'den + serit.py'nin yapay harita hatası; öteki denemelerdeki benzetim

Yol, NAC modelinin içinde kalan ve NAC'a göre sürülebilir (62,5 m'de en çok 15 derece) rastgele bir yoldur. SLDEM'in
bozuk olduğu yerlerden geçen yollar atılmaz. 20 km'lik yollar dik modellere sığmadığı için ayrı bir denemedir.

    python kod/nac_sinama.py --n 3 --tohum 100 --hatasiz --cikti sonuclar/nac_saglama.csv
    python kod/nac_sinama.py --n 30 --tohum 90000 --cikti sonuclar/nac_sinama.csv
    python kod/nac_sinama.py --n 20 --tohum 95000 --uzun --cikti sonuclar/nac_sinama_20km.csv

Uçtan uca gerçek veri: Dünya görüntüsünün hatası gerçek uydu görüntülerinden (uydu_cozumle.py --tablo), arazi NAC'tan gelir.

    python kod/nac_sinama.py --kaynak nac --dunya sonuclar/uydu_dunya.csv --tasarim sonuclar/ilk_deneme.csv --n 30 --tohum 120000 --cikti sonuclar/uctan_uca.csv
    python kod/nac_sinama.py --kaynak nac --dunya sonuclar/uydu_dunya.csv --tasarim sonuclar/ilk_deneme.csv --n 20 --tohum 125000 --uzun --cikti sonuclar/uctan_uca_20km.csv

Yerçekimi sapması (cekim.py): aynı yollar bir de sapmayla aranır. Karşılaştırma uctan_uca.csv ile, aynı tohumlarda; geniş arama
yalnız iki aşamalı arama isterse yapılır.

    (yukarıdaki iki satır) --cekim duzeltmesiz duzeltmeli --cikti sonuclar/cekim_uctan_uca.csv ve cekim_uctan_uca_20km.csv
"""
import argparse
import multiprocessing
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

import serit as s
from serit_calistir import dunya_tablosu

KLASOR = s.KARO.parent / "nac"
# kuzey karosundaki deniz yerleri (nac_sec.py'nin kuralıyla, 30 Aralık 2026). Sıraları tohuma girer: sona eklendiler, ilk on yerin yolları değişmedi
KUZEY = ("ALDROVANDI2", "APOLLO11", "APOLLO15_2", "ARAGO2_1", "CARRELIMP01", "CAUCHY", "DORSUMNICOL",
         "GARDNER01", "ISISOSIRIS", "JANSENU01", "LAMONTIMP1", "LINNECRATER", "LUNOKHOD2", "MANILUS",
         "MASKELYNE", "MENELAUS", "MONSESAM", "MTMARILYN", "RILLERDGE", "SERENRIDGE1", "SNASCONE01",
         "SOSIGENES01")
DENIZ = ("ROSSECRTR", "SWFECUNPIT1") + KUZEY
ILK = ("ROSSECRTR", "SWFECUNPIT1", "APOLLO16", "DOLLANDB", "FRSHCRATER18", "NECTRIMI", "NECTRIMII", "POLYBIUSK01", "THEOPHILUS", "THEOPHILUS1")
YER = ILK + KUZEY
KISA_YER = ("FRSHCRATER18", "POLYBIUSK01", "THEOPHILUS1", "APOLLO11", "GARDNER01", "LINNECRATER")       # 20 km'lik sürülebilir yol yok denecek kadar az
KISA, UZUN = (1, 2, 5, 10), (20,)
CEKIM = {"yok": None, "duzeltmesiz": (1, None), "duzeltmeli": (1, 0), "kusursuz": (1, 1)}     # (gerçek, aracın düzeltmesi)
KAYNAK = {"nac": 0.0, "yapay": s.HARITA_HATASI}                  # profile eklenen yapay harita hatası, m


class Nac:
    """Sıkıştırılmamış NAC GeoTIFF'inden tek tek nokta okur. Eş dikdörtgen izdüşüm; merkez boylamı dosyadan (çoğunda 180, üçünde 0 derece)."""

    def __init__(self, ad):
        self.ham = np.memmap(KLASOR / f"NAC_DTM_{ad}.TIF", "u1", "r")
        ifd, = struct.unpack("<I", self.ham[4:8].tobytes())
        n, = struct.unpack("<H", self.ham[ifd:ifd + 2].tobytes())
        e = {}
        for i in range(n):
            t, tur, k, _ = struct.unpack("<HHII", self.ham[ifd + 2 + 12 * i:ifd + 14 + 12 * i].tobytes())
            tip = {1: "u1", 2: "S1", 3: "<u2", 4: "<u4", 12: "<f8"}.get(tur)
            if tip:
                boy = k * np.dtype(tip).itemsize
                y = ifd + 10 + 12 * i
                y = y if boy <= 4 else struct.unpack("<I", self.ham[y:y + 4].tobytes())[0]
                e[t] = np.frombuffer(self.ham[y:y + boy].tobytes(), tip)
        assert e[259][0] == 1 and e[258][0] == 32, "sıkıştırılmış ya da float32 değil"
        self.sutun, self.satir = int(e[256][0]), int(e[257][0])
        r = np.arange(self.satir)
        kat = int(e[278][0])
        self.adres = e[273].astype(np.int64)[r // kat] + (r % kat) * self.sutun * 4      # satır başlarının yeri
        self.px, (self.x0, self.y0) = e[33550][:2], e[33922][3:5]
        geo = e[34735].reshape(-1, 4)[1:]
        sayi = lambda k: float(e[34736][geo[geo[:, 0] == k][0, 3]])
        self.enlem_ts = sayi(3078)                                                        # ProjStdParallel1
        self.boylam0 = np.radians(next(sayi(k) for k in (3088, 3080) if (geo[:, 0] == k).any()))      # ProjCenterLong ya da ProjNatOriginLong

    def sinir(self):
        """Modelin sınır kutusu, radyan: (batı, doğu), (güney, kuzey)."""
        x = (self.x0 + np.array([0, self.sutun]) * self.px[0]) / (s.RM * np.cos(self.enlem_ts * s.D2R)) + self.boylam0
        return x, (self.y0 - np.array([self.satir, 0]) * self.px[1]) / s.RM

    def oku(self, r, c):
        q = self.adres[r] + c * 4
        return self.ham[q[..., None] + np.arange(4)].copy().view("<f4")[..., 0]

    def __call__(self, lat, lon):
        """Çift doğrusal yükseklik (m); model dışında ya da boşlukta NaN."""
        c = ((lon - self.boylam0) * s.RM * np.cos(self.enlem_ts * s.D2R) - self.x0) / self.px[0] - 0.5
        r = (self.y0 - lat * s.RM) / self.px[1] - 0.5
        i, j = np.floor(r).astype(int), np.floor(c).astype(int)
        ic = (i >= 0) & (j >= 0) & (i < self.satir - 1) & (j < self.sutun - 1)
        i, j = np.where(ic, i, 0), np.where(ic, j, 0)
        z = np.stack([self.oku(i, j), self.oku(i, j + 1), self.oku(i + 1, j), self.oku(i + 1, j + 1)]).astype(float)
        ic &= (np.abs(z) < 2e4).all(0)
        a, b = r - i, c - j
        return np.where(ic, (z[0] * (1 - b) + z[1] * b) * (1 - a) + (z[2] * (1 - b) + z[3] * b) * a, np.nan)

    def rastgele(self, rng):
        """Modelin sınır kutusunda, alana göre eşit dağılmış bir yer."""
        x = self.x0 + rng.uniform(0, self.sutun) * self.px[0]
        y = self.y0 - rng.uniform(0, self.satir) * self.px[1]
        return y / s.RM, x / (s.RM * np.cos(self.enlem_ts * s.D2R)) + self.boylam0


model = lru_cache(Nac)


def yol_uret(rng, yer, e, uzunluk_km, kaynak):
    """serit.yol_uret'in NAC modeli içindeki karşılığı. Yolu her iki kaynakta da NAC belirler; z kaynağa göre değişir."""
    s.karo_sec("kuzey" if yer in KUZEY else "guney")
    m, n = model(yer), int(uzunluk_km * 1000 / s.ADIM)
    for i in range(1, 200001):
        lat, lon = m.rastgele(rng)
        yon = rng.uniform(0, 2 * np.pi) + 30 * s.D2R * s._iliskili(rng, n, 3000.0, s.ADIM)
        a = np.r_[0, np.cumsum(np.cos(yon))] * s.ADIM
        b = np.r_[0, np.cumsum(np.sin(yon))] * s.ADIM
        yk, yd = s.dunya_yonu(lat, lon, e)
        la, lo = s.yol_noktasi(lat, lon, yk, yd, a, b)
        z = m(la, lo)
        if np.isfinite(z).all() and np.abs(np.diff(z)).max() / s.ADIM < s.EN_DIK:
            break
    else:
        raise RuntimeError(f"{yer}: sürülebilir yol bulunamadı")
    r, c = s.piksel(la, lo, (0, 0))
    r0, c0 = int(r.min()) - 6, int(c.min()) - 6
    H = s.kes(r0, int(r.max()) + 8, c0, int(c.max()) + 8)
    h = map_coordinates(s.cv2.GaussianBlur(H, (0, 0), s.HARITA_YUMUSATMA / s.PIKSEL_M), [r - r0, c - c0], order=1)
    teta = np.arccos(np.clip(s.birim(lat, lon) @ e, -1, 1))
    f = z - h
    return dict(lat=lat, lon=lon, teta=teta, yon=yon, a=a, b=b, z=z if kaynak == "nac" else h, son=(la, lo), ara=i,
                fark_std=float(np.std(f)), fark_en_cok=float(np.abs(f - np.median(f)).max()))


def deneme(tohum, yer, dunya, kaynak, uzunluk, hata=1.0, cekim="yok", genis=True):
    tut = {}

    def uret(rng, ad, e):
        tut.update(yol_uret(rng, ad, e, uzunluk[-1], kaynak))
        return tut
    r = s.deneme(tohum, yer, dunya, hata, KAYNAK[kaynak], uret=uret, sira=100 + YER.index(yer), uzunluk=uzunluk,
                 cekim=CEKIM[cekim], genis=genis)
    return [dict(x, kaynak=kaynak, **({} if cekim == "yok" else dict(cekim=cekim)), tur="deniz" if yer in DENIZ else "yayla", harita_farki_std_m=tut["fark_std"],
                 harita_farki_en_cok_m=tut["fark_en_cok"], yol_arama=tut["ara"]) for x in r]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=30, help="yer başına yol")
    p.add_argument("--tohum", type=int, default=90000, help="ilk rastgele tohum")
    p.add_argument("--yer", nargs="+", default=YER, choices=YER, help="yalnız bu yerler")
    p.add_argument("--uzun", action="store_true", help="20 km'lik yollar, dik üç yer dışında")
    p.add_argument("--hatasiz", action="store_true", help="sağlama: araç hatası ve yapay harita hatası yok")
    p.add_argument("--kamera", default="orta")
    p.add_argument("--dunya", default="sonuclar/ilk_deneme.csv", help="Dünya görüntüsünden gelen hatalar")
    p.add_argument("--tasarim", default=None, help="şeridin boyunu belirleyen hatalar (verilmezse --dunya)")
    p.add_argument("--kaynak", nargs="+", default=list(KAYNAK), choices=list(KAYNAK))
    p.add_argument("--cekim", nargs="+", default=["yok"], choices=list(CEKIM), help="yerçekimi sapması")
    p.add_argument("--surec", type=int, default=min(12, max(1, (os.cpu_count() or 2) - 1)))
    p.add_argument("--cikti", default="sonuclar/nac_yeni.csv")
    a = p.parse_args()
    t0 = time.time()
    dunya = dunya_tablosu(a.dunya, a.kamera, a.tasarim)
    yerler, uzunluk = ([y for y in a.yer if y not in KISA_YER], UZUN) if a.uzun else (a.yer, KISA)
    satirlar = []
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as havuz:
        isler = [havuz.submit(deneme, t, y, dunya, k, uzunluk, 0.0 if a.hatasiz else 1.0, g,
                              True if a.cekim == ["yok"] else "gerekirse")
                 for t in range(a.tohum, a.tohum + a.n) for y in yerler for k in a.kaynak for g in a.cekim]
        for i, f in enumerate(as_completed(isler), 1):
            satirlar += f.result()
            if i % 50 == 0 or i == len(isler):
                print(f"{i}/{len(isler)}  ({time.time() - t0:.0f} s)", flush=True)
    t = pd.DataFrame(satirlar).rename(columns=dict(arazi="yer")).sort_values(["yer", "kaynak"] + ["cekim"] * (a.cekim != ["yok"]) + ["yontem", "tohum", "uzunluk_km"])
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.cikti, index=False)
    print("yazıldı:", a.cikti)


if __name__ == "__main__":  # Windows'ta çoklu süreç için şart
    main()
