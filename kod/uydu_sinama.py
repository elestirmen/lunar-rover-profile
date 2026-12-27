"""Gerçek bulut sınaması: diskin dönüklüğü ve merkezi, gerçek uydu görüntüsünde ne kadar şaşıyor?

Eşleştirme benzetim.py'deki gibidir, hiçbir ayarı değiştirilmez. Yalnız gözlem değişir:

    gercek    GOES-16, GOES-17 ya da Himawari-8 tam disk görüntüsü (0,47 µm); rastgele döndürülüp kaydırılarak kameraya düşürülür
    yapay     aynı tarih ve bakışta benzetimin yapay bulutları (görüntü başına --yapay ayrı bulut)
    bulutsuz  sağlama: bulut ve gürültü yok
    model     sağlama: bulutsuz model uydu dosyası biçiminde (satır satır taranarak) üretilir ve gerçek görüntüyle aynı yoldan geçer

Uydu Dünya'yı tek karede çekmez, yaklaşık 9,5 dakikada kuzeyden güneye tarar; o sırada aydınlık sınırı 2,4 derece kayar ve
görüntüde eğik çıkar (diskte yaklaşık 1 derecelik yalancı dönüklük). Ay'daki kamera tek kare çeker. Bu yüzden gerçek görüntünün
karşılaştırma modelinde Güneş, her satırda o satırın tarama anına göre hesaplanır.

Kamera uydunun yerindedir: Dünya'ya 42.164 km'den, ekvatorun üstünden bakar. Disk, Ay'daki kameralarla aynı piksel çapındadır.
Yakından bakınca aydınlık sınırının ötesindeki karanlık (ya da hilalin kendisi) kısmen ufkun arkasında kalır. Bu yüzden evre,
görünen diske göre ölçülür (gorunen_aydinlik); Ay'dan bakışta bu, bildiğimiz aydınlık oranına eşittir. Yöntemin 0,95 sınırı ve
Ay denemelerinin 0,03-0,95 aralığı bu ölçüyle uygulanır.

Görüntüler ikiye ayrılır: uydu başına ilk 12'si geliştirme (yöntemde değişiklik gerekirse yalnız bunlara bakılır), 28'i sınama.

    python kod/uydu_sinama.py --kaynak bulutsuz model --cikti sonuclar/uydu_saglama.csv
    python kod/uydu_sinama.py --kume gelistirme --cikti sonuclar/uydu_gelistirme.csv
    python kod/uydu_sinama.py --kume sinama --cikti sonuclar/uydu_sinama.csv
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

import benzetim as b

KUCUK = Path(__file__).parent.parent / "veri" / "uydu" / "kucuk"
GELISTIRME = 12                          # uydu başına
ORNEK_KM = 9.0                           # gerçek görüntüden örnek aralığı


def oku(uydu, zaman):
    with np.load(KUCUK / f"{uydu}_{zaman.replace(':', '')}.npz") as d:
        o = {k: d[k] for k in d.files}
    o["r"] = o["r"].astype(np.float32)
    return o


def bakis(zaman, lon0, H, sn=0.0):
    """Uydunun, Dünya'nın ve Güneş'in yeri (km, ICRF, Dünya merkezli) ve Dünya'nın yönelimi; zamandan sn saniye sonra."""
    t = b._S["ts"].from_datetime(datetime.strptime(zaman, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc) + timedelta(seconds=float(sn)))
    RE = b._S["itrs"].rotation_at(t)
    l = np.radians(lon0)
    O = RE.T @ (H / 1000 * np.array([np.cos(l), np.sin(l), 0.0]))
    rS = (b._S["S"].at(t) - b._S["E"].at(t)).position.km
    return O, np.zeros(3), rS, RE, t.tdb


def gorunen_aydinlik(O, rS):
    """Güneş doğrultusunda disk çapının aydınlık payı."""
    D = np.linalg.norm(O)
    s = (O / D) @ (rS / np.linalg.norm(rS))                                    # sınırın bakış ekseninden açısının sinüsü
    return (1 + b.A * s / (D - b.A * np.sqrt(1 - s * s)) / np.tan(np.arcsin(b.A / D))) / 2


def uydu_ciz(d, ifov, yari, donme, kayma):
    """Uydu görüntüsünü kameraya düşürür: benzetim.dunya_ciz ile aynı eksenler, aynı bulanıklık."""
    ss = max(2, int(np.ceil(ifov * (d["H"] - d["a"]) / 1000 / ORNEK_KM)))
    N = (2 * yari + 1) * ss
    g = (np.arange(N) + 0.5) / ss - yari - 0.5
    U, V = np.meshgrid(g - kayma[0], g - kayma[1])
    c, s = np.cos(donme), np.sin(donme)
    dogu, kuzey = (c * U - s * V) * ifov, -(s * U + c * V) * ifov             # Dünya'ya bakan eksene göre teğet düzlem
    r = np.sqrt(1 + dogu ** 2 + kuzey ** 2)
    x, y = (np.arcsin(dogu / r), np.arctan(kuzey)) if d["goes"] else (np.arctan(dogu), np.arcsin(kuzey / r))
    im = map_coordinates(d["r"], [(y - d["y0"]) / d["dy"], (x - d["x0"]) / d["dx"]], order=1, cval=0.0).astype(np.float32)
    im = cv2.GaussianBlur(im, (0, 0), 0.7 * ss)
    return cv2.resize(im, (N // ss, N // ss), interpolation=cv2.INTER_AREA)


DUGUM = 8                                # tarama boyunca kaç anda model çizilir (arası doğrusal)


def taranmis_model(d, zaman, ifov, yari, ss):
    """Bulutsuz model, uydunun taradığı gibi: her satır kendi anının Güneş'iyle."""
    sn = np.linspace(d["sn"].min(), d["sn"].max(), DUGUM)
    K = []
    for q in sn:
        O, rE, rS, RE, _ = bakis(zaman, float(d["lon0"]), float(d["H"]), q)
        K.append(b.dunya_ciz(O, rE, rS, RE, ifov, yari, ss))
    g = (np.arange(2 * yari + 1) - yari) * ifov
    dogu, kuzey = np.meshgrid(g, -g)
    y = np.arctan(kuzey) if d["goes"] else np.arcsin(kuzey / np.sqrt(1 + dogu ** 2 + kuzey ** 2))
    t = np.interp((y - d["y0"]) / d["dy"], np.arange(len(d["sn"])), d["sn"])
    k = np.clip((t - sn[0]) / (sn[1] - sn[0]), 0, DUGUM - 1.001)
    i, f = k.astype(int), (k % 1).astype(np.float32)
    K = np.stack(K)
    s, u = np.indices(i.shape)
    return K[i, s, u] * (1 - f) + K[i + 1, s, u] * f


def model_diski(d, zaman):
    """Sağlama: bulutsuz modelin uydu ızgarasındaki hâli. dunya_ciz'den bağımsız geometri, satır satır tarama anı."""
    n, m = d["r"].shape
    x, y = np.meshgrid(d["x0"] + d["dx"] * np.arange(m), d["y0"] + d["dy"] * np.arange(n))
    if d["goes"]:
        k = np.tan(y)
        v = np.stack([-np.cos(x) / np.sqrt(1 + k * k), np.sin(x), np.cos(x) * k / np.sqrt(1 + k * k)], -1)
    else:
        v = np.stack([-np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)], -1)
    e = np.array([1 / d["a"], 1 / d["a"], 1 / d["b"]])
    p0, q = np.array([d["H"], 0, 0]) * e, v * e
    A, B, C = (q * q).sum(-1), q @ p0, p0 @ p0 - 1
    disk = B * B - A * C
    P = p0 + q * ((-B - np.sqrt(np.maximum(disk, 0))) / A)[..., None]
    nr = P * e
    nr /= np.linalg.norm(nr, axis=-1, keepdims=True)
    lat, lon = np.degrees(np.arcsin(nr[..., 2])), np.degrees(np.arctan2(P[..., 1], P[..., 0])) + float(d["lon0"])
    l0, S = np.radians(float(d["lon0"])), []
    dn = np.linspace(d["sn"].min(), d["sn"].max(), 12)
    for q in dn:
        _, _, rS, RE, _ = bakis(zaman, float(d["lon0"]), float(d["H"]), q)
        g = RE @ (rS / np.linalg.norm(rS))
        S.append([np.cos(l0) * g[0] + np.sin(l0) * g[1], -np.sin(l0) * g[0] + np.cos(l0) * g[1], g[2]])
    g = np.stack([np.interp(d["sn"], dn, c) for c in np.array(S).T], -1)              # satır başına Güneş yönü
    mu0 = np.clip(np.einsum("ijk,ik->ij", nr, g), 0, None)
    alb = b._yuzey_albedo(lat.ravel(), ((lon + 180) % 360 - 180).ravel()).reshape(lat.shape)
    return np.where(disk > 0, (alb * (1 - b.ORT_BULUT) + b.BULUT_ALBEDO * b.ORT_BULUT + b.PUS) * mu0, 0).astype(np.float32)


def gurultule(im, rng, gurultu=0.01):
    """benzetim.gozlem_uret'teki gibi: pozlama, gürültü, 8 bit."""
    tepe = np.quantile(im[im > .003], 0.99)
    im = im / tepe * 200 + rng.normal(0, gurultu * 200, im.shape)
    return (np.round(np.clip(im, 0, 255)) / 200 * tepe).astype(np.float32)


def deneme(sira, uydu, zaman, kume, kamera, kaynak, tekrar):
    b.hazirla()
    d = oku(uydu, zaman)
    rng = np.random.default_rng([sira, list(b.KAMERALAR).index(kamera), ("gercek", "yapay", "bulutsuz", "model").index(kaynak), tekrar])
    O, rE, rS, RE, jd = bakis(zaman, float(d["lon0"]), float(d["H"]), (d["sn"].min() + d["sn"].max()) / 2)         # taramanın ortası
    cap, ss = b.KAMERALAR[kamera]
    ifov, yari = 2 * np.tan(np.arcsin(b.A / np.linalg.norm(O))) / cap, int(cap * 0.62) + 3
    donme, kayma, ho = rng.uniform(-np.pi, np.pi), rng.uniform(-3, 3, 2), yari + 4
    taranan = kaynak in ("gercek", "model")
    if kaynak == "gercek":
        obs = gurultule(uydu_ciz(d, ifov, ho, donme, kayma), rng)
    elif kaynak == "model":
        obs = uydu_ciz(dict(d, r=model_diski(d, zaman)), ifov, ho, donme, kayma)
    else:
        obs = b.dunya_ciz(O, rE, rS, RE, ifov, ho, ss, donme, kayma, b.rastgele_bulut(rng) if kaynak == "yapay" else None)
        if kaynak == "yapay":
            obs = gurultule(obs, rng)
    isik = (1 + (O / np.linalg.norm(O)) @ (rS / np.linalg.norm(rS))) / 2
    gor = gorunen_aydinlik(O, rS)
    olcut, ilk = "sinir" if gor < 0.95 else "doku", None
    tmp = taranmis_model(d, zaman, ifov, yari, ss) if taranan else b.dunya_ciz(O, rE, rS, RE, ifov, yari, ss)
    for _ in range(2):
        aci, mrk = b.eslestir(obs, tmp, yari, cap, ilk, olcut)
        ilk = (aci, *mrk)
    dm = np.asarray(mrk) - ho - kayma                                          # merkez hatası, piksel (görüntü ekseninde)
    c, s = np.cos(donme), np.sin(donme)
    dogu, guney = c * dm[0] - s * dm[1], s * dm[0] + c * dm[1]                   # Dünya'nın doğusu ve güneyi yönünde
    x, y, z, _ = b.bakis_eksenleri(O, rE, RE)
    g = rS / np.linalg.norm(rS)
    gx, gy = g @ x, g @ y                                                      # Güneş'in görüntüdeki yönü
    n = np.hypot(gx, gy)
    return dict(uydu=uydu, zaman=zaman, kume=kume, kamera=kamera, kaynak=kaynak, tekrar=tekrar, jd_tdb=jd, dunya_aydinligi=isik, gorunen_aydinlik=gor,
                donme_hatasi_der=np.degrees((-aci - donme + np.pi) % (2 * np.pi) - np.pi), merkez_dogu_px=dogu, merkez_guney_px=guney,
                merkez_gunes_px=(dogu * gx + guney * gy) / n, merkez_dik_px=(-dogu * gy + guney * gx) / n)


def _is(a):
    return deneme(*a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kume", nargs="+", default=["gelistirme", "sinama"], choices=["gelistirme", "sinama"])
    p.add_argument("--kaynak", nargs="+", default=["gercek", "yapay"], choices=["gercek", "yapay", "bulutsuz", "model"])
    p.add_argument("--kamera", nargs="+", default=list(b.KAMERALAR), choices=list(b.KAMERALAR))
    p.add_argument("--yapay", type=int, default=3, help="görüntü başına yapay bulut sayısı")
    p.add_argument("--surec", type=int, default=min(14, max(1, (os.cpu_count() or 2) - 1)))
    p.add_argument("--cikti", default="sonuclar/uydu_yeni.csv")
    a = p.parse_args()
    t = pd.read_csv("sonuclar/uydu_adaylari.csv")
    t["kume"] = np.where(t.groupby("uydu").cumcount() < GELISTIRME, "gelistirme", "sinama")
    isler = [(int(i), r.uydu, r.zaman, r.kume, k, q, n) for i, r in t.iterrows() if r.kume in a.kume for k in a.kamera for q in a.kaynak
             for n in range(a.yapay if q == "yapay" else 1)]
    t0 = time.time()
    with ProcessPoolExecutor(a.surec, mp_context=multiprocessing.get_context("spawn")) as h:
        R = pd.DataFrame(h.map(_is, isler, chunksize=4))
    R.to_csv(a.cikti, index=False, float_format="%.6f")
    print(f"{len(R)} deneme, {time.time() - t0:.0f} s, yazıldı: {a.cikti}")
    R["m"], R["d"] = np.hypot(R.merkez_dogu_px, R.merkez_guney_px), R.donme_hatasi_der.abs()
    R["evre"] = np.where(R.gorunen_aydinlik >= .95, "dolun", np.where(R.gorunen_aydinlik < .03, "ince", "olagan"))
    print(R.groupby(["evre", "kamera", "kaynak"]).agg(n=("d", "size"), donme_ortanca=("d", "median"), donme90=("d", lambda x: x.quantile(.9)), donme_en_cok=("d", "max"),
                                             kaba=("d", lambda x: int((x > 10).sum())), merkez_px=("m", "median"), merkez_px95=("m", lambda x: x.quantile(.95))).round(3).to_string())


if __name__ == "__main__":  # Windows'ta çoklu süreç için şart
    main()
