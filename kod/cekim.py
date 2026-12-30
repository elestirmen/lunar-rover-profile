"""Yerçekimi sapması: çekül doğrultusu Ay'ın merkezinden ne kadar ayrılıyor, bu konumu ne kadar kaydırıyor?

GRAIL modelinden (GRGM660PRIM, veri/grail/gggrx_0660pm_sha.tab) iki alan üretir ve veri/grail/karo_sapma.npy'ye (kuzey karosu: karo_sapma_kuzey.npy) yazar
(64 piksel / derece, SLDEM karosunun alanı; bileşenler: kuzey sapması, doğu sapması [radyan], geoit yüksekliği [m]):

    0  model   GRAIL, KES derecesine kadar; aracın elinde olabilecek düzeltme
    1  gercek  model + GRAIL'in göremediği kısa dalgalar (SLDEM arazisinin çekiminden kestirilir)

Sapma, "yukarı" yönünün kuzeye ve doğuya eğimidir. Düzeltmeyen araç kendini tam o kadar kuzeyde ve doğuda sanır.

    python kod/cekim.py --sina      nokta kütle ve arazi sınaması
    python kod/cekim.py             karo_sapma.npy, özet tablo ve sonuclar/cekim_sapmasi.csv
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

import serit as s

KLASOR = s.KARO.parent / "grail"
KES = 420                      # bu dereceden sonrası GRAIL'den değil araziden (bkz. --sina: araziyle bağıntı burada düşüyor)
PPD = 64
YOGUNLUK = 2550.0              # kg/m3, GRAIL'den bulunan ortalama kabuk yoğunluğu (Wieczorek 2013)
G = 6.6743e-11
YS = s.D2R / 3600


@lru_cache(1)
def katsayilar():
    yol = KLASOR / "gggrx_0660pm_sha.tab"
    with open(yol) as f:
        bas = [float(x) for x in f.readline().split(",")[:4]]
    R, GM, N = bas[0] * 1e3, bas[1] * 1e9, int(bas[3])
    d = np.loadtxt(yol, delimiter=",", skiprows=1)
    assert len(d) == (N + 1) * (N + 2) // 2 - 1 and tuple(d[-1, :2]) == (N, N)
    n, m = d[:, 0].astype(int), d[:, 1].astype(int)
    C, S, H = (np.zeros((N + 1, N + 1)) for _ in range(3))
    C[n, m], S[n, m], H[n, m] = d[:, 2], d[:, 3], np.hypot(d[:, 4], d[:, 5])
    return R, GM, C, S, H


def sentez(lat, lon, r, C, S, R, GM, n0=2, n1=None):
    """Enlem x boylam ağında (radyan) bozucu çekim. Döner: T [m2/s2], kuzey, doğu bileşenleri [m/s2]; şekil (r, enlem, boylam)."""
    n1 = n1 or len(C) - 1
    t, u, r = np.sin(lat), np.cos(lat), np.atleast_1d(r).astype(float)
    m = np.arange(n1 + 1)
    A = np.zeros((4, len(r), len(lat), n1 + 1))                       # cos ve sin toplamları: T, kuzey türevi
    Pmm, P1, P2 = np.ones(len(lat)), np.zeros((len(lat), n1 + 1)), np.zeros((len(lat), n1 + 1))
    for n in range(n1 + 1):
        P = np.zeros_like(P1)
        if n:
            Pmm = Pmm * u * np.sqrt((2 * n + 1) / (2 * n) * (2 if n == 1 else 1))
            k = m[:n]
            a = np.sqrt((2 * n - 1) * (2 * n + 1) / ((n - k) * (n + k)))
            b = np.sqrt((2 * n + 1) * (n + k - 1.0) * (n - k - 1.0) / ((n - k) * (n + k) * max(2 * n - 3, 1)))
            P[:, :n] = a * t[:, None] * P1[:, :n] - b * P2[:, :n]
        P[:, n] = Pmm
        if n >= n0:
            k = m[:n + 1]
            f = np.sqrt((n * n - k * k) * (2 * n + 1) / max(2 * n - 1, 1))
            dP = (-n * t[:, None] * P[:, :n + 1] + f * P1[:, :n + 1]) / u[:, None]
            q = ((R / r) ** n)[:, None, None]
            for i, (X, Y) in enumerate(((C, P[:, :n + 1]), (S, P[:, :n + 1]), (C, dP), (S, dP))):
                A[i, :, :, :n + 1] += q * (X[n, :n + 1] * Y)
        P1, P2 = P, P1
    c, d = np.cos(np.outer(m, lon)), np.sin(np.outer(m, lon))
    g = (GM / r)[:, None, None]
    T = g * (A[0] @ c + A[1] @ d)
    kuzey = g / r[:, None, None] * (A[2] @ c + A[3] @ d)
    dogu = g / r[:, None, None] / u[:, None] * (A[1] * m @ c - A[0] * m @ d)
    return T, kuzey, dogu


def me_pa(lat, lon):
    """Haritanın eksenleri (ortalama Dünya) -> GRAIL'in asal eksenleri, DE421 açıları. Yerde yaklaşık 0,9 km."""
    a, b, c = 67.92 * YS, 78.56 * YS, 0.30 * YS
    p = s.birim(lat, lon) @ np.array([[1, a, -b], [-a, 1, c], [b, -c, 1]]).T
    return np.arcsin(p[..., 2] / np.linalg.norm(p, axis=-1)), np.arctan2(p[..., 1], p[..., 0])


def arazi(ppd=PPD, karo="guney"):
    """SLDEM karosu (kuzey ya da güney, tek başına), m, alan ortalamasıyla küçültülmüş."""
    k = s.PPD // ppd
    a = np.memmap(s.KARO.parent / s.KAROLAR[karo][0][0], "<f4", "r", shape=(s.KARO_SATIR, s.SUTUN))
    return a[:].reshape(s.KARO_SATIR // k, k, s.SUTUN // k, k).mean((1, 3)) * 1000.0


def arazi_cekimi(h, n0, n1=None):
    """Arazinin yüzeydeki çekimi, düzlemde ve ilk derecede. Yalnız n0'dan büyük dereceler (n1'e kadar). Döner: T, kuzey, doğu."""
    R, C = h.shape
    pay = np.pad(h - h.mean(), 128, mode="reflect")
    boy = s.RM * s.D2R / PPD
    ky = -2 * np.pi * np.fft.fftfreq(pay.shape[0], boy)[:, None]                  # satır aşağı = güney
    kx = 2 * np.pi * np.fft.rfftfreq(pay.shape[1], boy * np.cos(15 * s.D2R))[None]
    k = np.hypot(kx, ky)
    k[0, 0] = 1
    n = k * s.RM - 0.5
    F = np.fft.rfft2(pay) * 2 * np.pi * G * YOGUNLUK / k * ((n > n0) & (n <= (n1 or 1e9)))
    geri = lambda x: np.fft.irfft2(x, pay.shape)[128:-128, 128:-128]
    assert geri(F).shape == (R, C)
    return geri(F), geri(F * 1j * ky), geri(F * 1j * kx)


def grail_karo(n0, n1, karo="guney", ag=0.05, kat=np.arange(-5.0, 6.1, 1.5)):
    """GRAIL alanı, karonun 64 piksel / derecelik ağında ve arazinin yüzeyinde."""
    R, GM, C, S, _ = katsayilar()
    ust = s.KAROLAR[karo][1]
    orta = ust - 15 * s.D2R
    la, lo = ust / s.D2R + np.arange(0.5, -30.51, -ag), np.arange(-0.5, 45.51, ag)
    # eksen farkı küçük bir öteleme gibi uygulanır (karo içinde değişimi 0,3 km'nin altında)
    a, b = me_pa(orta, 22.5 * s.D2R)
    X = np.stack(sentez(la * s.D2R + a - orta, lo * s.D2R + b - 22.5 * s.D2R, s.RM + kat * 1e3, C, S, R, GM, n0, n1))
    h = arazi(karo=karo)
    i = (0.5 + (np.arange(h.shape[0]) + 0.5) / PPD) / ag
    j = (0.5 + (np.arange(h.shape[1]) + 0.5) / PPD) / ag
    I, J = np.meshgrid(i, j, indexing="ij")
    K = np.clip((h / 1e3 - kat[0]) / (kat[1] - kat[0]), 0, len(kat) - 1.001)
    alt = K.astype(int)
    cikti = []
    for x in X:
        dilim = np.stack([map_coordinates(y, [I, J], order=3) for y in x])
        d0, d1 = (np.take_along_axis(dilim, (alt + q)[None], 0)[0] for q in (0, 1))
        cikti.append(d0 + (d1 - d0) * (K - alt))
    return cikti


def sapma(T, kuzey, dogu):
    g = 4.9028e12 / s.RM ** 2
    return np.stack([-kuzey / g, -dogu / g, T / g]).astype(np.float32)


# ---------------------------------------------------------------- denemelerin okuduğu alan
DOSYA = {"guney": KLASOR / "karo_sapma.npy", "kuzey": KLASOR / "karo_sapma_kuzey.npy"}


class Alan:
    """Kullanılan karonun sapma dosyasının bir katmanı. Çağrı: (kuzey sapması, doğu sapması, geoit yüksekliği)."""

    def __init__(self, karo, katman):
        self.a, self.ust = np.load(DOSYA[karo], mmap_mode="r")[katman], s.KAROLAR[karo][1]

    def __call__(self, lat, lon):
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        yer = np.stack([(self.ust - lat.ravel()) / s.D2R * PPD - 0.5, lon.ravel() / s.D2R * PPD - 0.5])
        return [map_coordinates(x, yer, order=1, mode="nearest", output=float).reshape(lat.shape)[()] for x in self.a]

    def geoit(self, kose, boyut):
        """Harita kesitinin piksellerinde geoit yüksekliği (m)."""
        def ag(bas, n, son):
            x = np.clip((bas + np.arange(n) + 0.5) * PPD / s.PPD - 0.5, 0, son - 1.001)
            return x.astype(int), np.float32(x % 1)
        (i, w), (j, v) = ag(kose[0], boyut[0], self.a.shape[1]), ag(kose[1], boyut[1], self.a.shape[2])
        i0, j0 = i[0], j[0]
        N = np.array(self.a[2, i0:i[-1] + 2, j0:j[-1] + 2])
        i, j = i - i0, j - j0
        A = N[i] * (1 - w)[:, None] + N[i + 1] * w[:, None]
        return A[:, j] * (1 - v) + A[:, j + 1] * v


_alan = lru_cache(Alan)


def alan(katman):
    return _alan(s.KARO_ADI, katman)


# ---------------------------------------------------------------- sınama ve üretim
def sina():
    R, GM, C, S, H = katsayilar()
    # 1. nokta kütle: katsayıları ve çekimi kapalı biçimde bilinir
    N, a, y0, x0 = 660, 0.97 * R, -12 * s.D2R, 33 * s.D2R
    rng = np.random.default_rng(3)
    p, Pmm = np.zeros((N + 1, N + 1)), 1.0
    t, u = np.sin(y0), np.cos(y0)
    for n in range(N + 1):
        if n:
            Pmm *= u * np.sqrt((2 * n + 1) / (2 * n) * (2 if n == 1 else 1))
            for m in range(n):
                p[n, m] = np.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m))) * t * p[n - 1, m] - (
                    np.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) / ((n - m) * (n + m) * (2 * n - 3))) * p[n - 2, m] if n - m > 1 else 0)
        p[n, n] = Pmm
    n, m = np.arange(N + 1)[:, None], np.arange(N + 1)[None]
    k = (a / R) ** n / (2 * n + 1) * p
    la, lo = np.sort(rng.uniform(-25, 5, 12)) * s.D2R, np.sort(rng.uniform(20, 45, 12)) * s.D2R
    T, kz, dg = (x[0] for x in sentez(la, lo, R + 1500, k * np.cos(m * x0), k * np.sin(m * x0), R, GM, 0, N))
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    f = s.birim(LA, LO) * (R + 1500) - s.birim(y0, x0) * a
    gv = -GM * f / np.linalg.norm(f, axis=-1)[..., None] ** 3
    kuz = np.stack([-np.sin(LA) * np.cos(LO), -np.sin(LA) * np.sin(LO), np.cos(LA)], -1)
    dog = np.stack([-np.sin(LO), np.cos(LO), 0 * LO], -1)
    e1, e2 = (gv * kuz).sum(-1), (gv * dog).sum(-1)
    o = np.hypot(e1, e2).max()
    print(f"nokta kütle: en büyük bağıl hata potansiyel {np.abs(T / (GM / np.linalg.norm(f, axis=-1)) - 1).max():.1e}, "
          f"kuzey {np.abs(kz - e1).max() / o:.1e}, doğu {np.abs(dg - e2).max() / o:.1e}")
    # 2. GRAIL ile arazinin çekimi aynı dalga boylarında: işaret, büyüklük ve GRAIL'in çözünürlüğü
    h = arazi()
    ic = (slice(3 * PPD, -3 * PPD),) * 2
    print("derece aralığı   bağıntı kuzey / doğu   GRAIL / arazi oranı   GRAIL sapması (etkin değer, yay sn)")
    for a, b in ((100, 200), (200, 300), (300, 420), (420, 500), (500, 580), (580, 660)):
        g, z = grail_karo(a + 1, b), arazi_cekimi(h, a, b)
        r = [np.corrcoef(g[i][ic].ravel(), z[i][ic].ravel())[0, 1] for i in (1, 2)]
        o = [(g[i][ic] * z[i][ic]).sum() / (z[i][ic] ** 2).sum() for i in (1, 2)]
        print(f"{a:4d}-{b:<4d}        {r[0]:6.2f} / {r[1]:.2f}          {o[0]:6.2f} / {o[1]:.2f}          "
              f"{np.sqrt(np.mean(sapma(*g)[:2, ic[0], ic[1]] ** 2) * 2) / YS:6.1f}")
    # 3. bütün Ay: JPL 2024 düzeltilmezse 5000 m'ye varan hata veriyor
    la, lo = np.arange(-89.75, 90, .5), np.arange(-179.75, 180, .5)
    x = sapma(*(q[0] for q in sentez(la * s.D2R, lo * s.D2R, s.RM, C, S, R, GM, 2, KES)))
    d, w = np.hypot(x[0], x[1]) * s.RM / 1e3, np.repeat(np.cos(la * s.D2R)[:, None], len(lo), 1)
    ag = lambda q, M: float(np.interp(q, np.cumsum(w[M][np.argsort(d[M])]) / w[M].sum(), np.sort(d[M])))
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    for ad, M in (("bütün Ay", d > -1), ("yakın yüz", np.abs(LO) < 90), ("güney kutbuna 40 dereceden yakın", LA < -50)):
        i = np.unravel_index(np.argmax(np.where(M, d, 0)), d.shape)
        print(f"{ad}: konum kayması km ortanca {ag(.5, M):.2f}, %95 {ag(.95, M):.2f}, en çok {d[i]:.2f} ({la[i[0]]:.1f}, {lo[i[1]]:.1f})")


def uret(karolar=tuple(s.KAROLAR)):
    from nac_sinama import YER, DENIZ, KUZEY, model as nac
    satir = []
    for karo in karolar:                                              # önce güney; kuzey dosyası ikisini alt alta tutar (s.karo_sec("kuzey") gibi)
        h = arazi(karo=karo)
        assert -5e3 < h.min() and h.max() < 5.5e3, "yükseklik ağın dışında"
        model = sapma(*grail_karo(2, KES, karo))
        gercek = model + sapma(*arazi_cekimi(h, KES))
        a = np.stack([model, gercek])
        np.save(DOSYA[karo], a if karo == "guney" else np.concatenate([a, np.load(DOSYA["guney"])], axis=2))
        la, lo = s.KAROLAR[karo][1] / s.D2R - (np.arange(h.shape[0]) + 0.5) / PPD, (np.arange(h.shape[1]) + 0.5) / PPD
        LA, LO = np.meshgrid(la, lo, indexing="ij")

        def ekle(ad, tur, M):
            x, y = model[:, M], gercek[:, M]
            satir.append(dict(yer=ad, tur=tur, kuzey_km=np.mean(x[0]) * s.RM / 1e3, dogu_km=np.mean(x[1]) * s.RM / 1e3,
                              kayma_ortanca_km=np.median(np.hypot(x[0], x[1])) * s.RM / 1e3, kayma_en_cok_km=np.hypot(x[0], x[1]).max() * s.RM / 1e3,
                              kalan_ortanca_km=np.median(np.hypot(*(y - x)[:2])) * s.RM / 1e3, kalan_en_cok_km=np.hypot(*(y - x)[:2]).max() * s.RM / 1e3))
        ekle("karonun tamamı" if karo == "guney" else "kuzey karonun tamamı", "", LA < 99)
        for ad, (g, k, b, d) in s.ARAZI.items() if karo == "guney" else ():
            ekle("benzetim alanı", ad, (LA > g) & (LA < k) & (LO > b) & (LO < d))
        for y in YER:
            if (y in KUZEY) != (karo == "kuzey"):
                continue
            n = nac(y)
            x, z = (q / s.D2R for q in n.sinir())
            ekle(y, "deniz" if y in DENIZ else "yayla", (LA > z[0]) & (LA < z[1]) & (LO > x[0]) & (LO < x[1]))
    t = pd.DataFrame(satir)
    t.to_csv("sonuclar/cekim_sapmasi.csv", index=False)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sina", action="store_true")
    sina() if p.parse_args().sina else uret()
