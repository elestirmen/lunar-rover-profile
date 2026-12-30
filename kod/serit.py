"""Şerit testi: aracın yükseklik profili, Dünya görüntüsünün verdiği şeridin içinde yerini bulabiliyor mu?

Konum, Dünya'nın tam altındaki noktaya göre kutupsal yazılır: teta (o noktaya uzaklık, Dünya'nın yüksekliğinden gelir)
ve fi (o nokta çevresindeki açı, diskin dönüklüğünden gelir). Şerit teta'da dar, fi'de uzun bir yay parçasıdır.
Araç yönünü Dünya'ya göre bilir; bu yüzden yolun kuzeye göre yönü her aday yerde ayrı hesaplanır.

Akış: rastgele yer ve yol -> gerçek profil (harita + harita hatası) -> odometri ve eğimölçerle ölçülen profil ->
kaba arama (118 m) -> en iyi adayların ince oturtulması -> aracın yolun sonundaki yeri.

Açılar aksi yazılmadıkça radyan, uzunluklar m, harita satır / sütun piksel.
"""
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

cv2.setNumThreads(1)

# SLDEM2015 karoları, 0 - 45 D: (kuzeyden güneye dosyalar, üst kenarın enlemi). Kullanılan harita karo_sec ile değişir, başta yalnız
# güneydeki karo. "kuzey" iki karoyu birlikte okur (30 K - 30 G): ekvatora yakın yerlerde şerit ve kare sınırı aşıyor.
KARO = Path(__file__).parent.parent / "veri" / "SLDEM2015_512_30S_00S_000_045_FLOAT.IMG"
KAROLAR = {"guney": ((KARO.name,), 0.0), "kuzey": (("SLDEM2015_512_00N_30N_000_045_FLOAT.IMG", KARO.name), np.pi / 6)}
KARO_ADI, UST = "guney", 0.0
KARO_SATIR = 15360
SATIR, SUTUN, PPD = KARO_SATIR, 23040, 512
RM = 1737400.0
D2R = np.pi / 180
PX_RAD = PPD / D2R                       # bir radyanda piksel
PIKSEL_M = RM / PX_RAD                   # 59,2 m

# enlem ve boylam sınırları (derece): alt, üst, batı, doğu
ARAZI = {"deniz": (-19.0, -11.5, 30.5, 38.5),       # Mare Nectaris'in içi
         "yayla": (-26.5, -4.0, 4.0, 22.0)}         # orta güney yaylaları
UZUNLUK_KM = (1, 2, 5, 10, 20)

# harita: harita_hatasi.py ile 18 NAC modelinden ölçüldü (ortanca 2,84 m, özilinti yarı boyu 89 m)
HARITA_YUMUSATMA, HARITA_HATASI, HATA_BOYU = 40.0, 2.9, 89.0
# araç (varsayım): oran ve yön için sabit pay + adım başına rastgele pay
ADIM = 62.5                              # odometri adımı
ORAN_SABIT, ORAN_ADIM = 0.02, 0.05       # yol uzunluğu
YON_SABIT, YON_ADIM = 0.2 * D2R, 1.0 * D2R
EGIM_SABIT, EGIM_ADIM = 0.05 * D2R, 0.1 * D2R       # eğimölçerin yunuslama hatası, yükseklik bundan toplanır
EGIMOLCER = 0.05 * D2R                   # Dünya görüntüsüyle birlikte kullanılan düşey, eksen başına
EN_DIK = np.tan(15 * D2R)                # araç bundan dik yere girmez
KAPSAMA = 0.975                          # şeridin eksen başına kapsaması (birlikte yaklaşık %95)

# arama
ARAMA_ADIMI = 2                          # kaba arama aralığı, piksel (118 m)
ORNEK = 2                                # profil örneği aralığı, odometri adımı (125 m)
ADAY = 100                               # ince oturtmaya giren aday sayısı
GENIS_KM = 300.0                         # şeritsiz aramanın kare kenarı
SIGMA = 3.2                              # örnek başına beklenen yükseklik farkı (harita + ölçüm)
# iki aşamalı arama: örnek başına maliyet bunu aşarsa şeritteki eşleme şüphelidir ve geniş alan da aranır.
# Gerçek yerin maliyetinin %95'i; geliştirme tohumları 1000-1059, iki arazi birlikte
UYUM_SINIRI = {1: 1.03, 2: 1.04, 5: 1.05, 10: 1.14, 20: 1.20}


def karo_sec(ad):
    """Bundan sonraki bütün harita okumaları bu karodan yapılır (süreç başına). Yol üreten işlevler çağırır."""
    global KARO_ADI, UST, SATIR
    KARO_ADI, (dosyalar, UST) = ad, KAROLAR[ad]
    SATIR = KARO_SATIR * len(dosyalar)


def kes(r0, r1, c0, c1):
    """Kullanılan haritanın [r0:r1, c0:c1] pikselleri, m. Birden çok karoya yayılabilir."""
    p = []
    for i, d in enumerate(KAROLAR[KARO_ADI][0]):
        a, b = max(r0 - i * KARO_SATIR, 0), min(r1 - i * KARO_SATIR, KARO_SATIR)
        if a < b:
            p.append(np.memmap(KARO.parent / d, "<f4", "r", shape=(KARO_SATIR, SUTUN))[a:b, c0:c1] * np.float32(1000))
    return p[0] if len(p) == 1 else np.concatenate(p) if p else np.empty((0, 0), np.float32)


def karoda_tut(lat, pay):
    """Enlemi, karonun kenarına pay (radyan) kalacak biçimde sınırlar."""
    return np.clip(lat, UST - 30 * D2R * (SATIR // KARO_SATIR) + pay, UST - pay)


# ---------------------------------------------------------------- geometri
def birim(lat, lon):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def dunya_yonu(lat, lon, e, cekim=None):
    """Verilen yerde Dünya'nın yatay yönü: (kuzey, doğu) bileşenleri. cekim (cekim.Alan) verilirse çekül doğrultusuna göre."""
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    k = -sl * co * e[0] - sl * so * e[1] + cl * e[2]
    d = -so * e[0] + co * e[1]
    if cekim is not None:
        x, y, _ = cekim(lat, lon)
        yukari = cl * co * e[0] + cl * so * e[1] + sl * e[2]
        k, d = k - yukari * x, d - yukari * y
    b = np.hypot(k, d)
    return k / b, d / b


def yol_noktasi(lat, lon, yk, yd, a, b):
    """Başlangıç + yolun Dünya'ya göre bileşenleri (a: Dünya'ya doğru, b: onun sağa diki değil, yukarı x a) -> enlem, boylam.

    Küre üstünde ikinci dereceye kadar açılım; 20 km'de hatası birkaç metre.
    """
    n = (a * yk + b * yd) / RM
    d = (a * yd - b * yk) / RM
    t = np.tan(lat)
    return lat + n - d * d * t / 2, lon + (d + n * d * t) / np.cos(lat)


def piksel(lat, lon, kose):
    return (UST - lat) * PX_RAD - 0.5 - kose[0], lon * PX_RAD - 0.5 - kose[1]


def uzaklik(p, q):
    a, b = birim(*p), birim(*q)
    return RM * 2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=-1) / 2, 0, 1))


def kutupsal(e):
    """Dünya'nın altındaki nokta çevresinde iki dik eksen."""
    u = np.array([0, 0, 1.0]) - e * e[2]
    u /= np.linalg.norm(u)
    return u, np.cross(e, u)


def gorunen_yer(lat, lon, cekim):
    """Çekülü düşey sanan aracın kendini sandığı yer."""
    if cekim is None:
        return lat, lon
    x, y, _ = cekim(lat, lon)
    return lat + x, lon + y / np.cos(lat)


def gercek_yer(lat, lon, cekim):
    """gorunen_yer'in tersi."""
    la, lo = lat, lon
    for _ in range(6 if cekim is not None else 0):
        x, y, _ = cekim(la, lo)
        la, lo = lat - x, lon - y / np.cos(la)
    return la, lo


def harita_kes(lat, lon, yari_m, cekim=None):
    """Karodan kare kesit, m ve hafif yumuşatılmış. Köşe pikseliyle döner. cekim verilirse yükseklikler geoitten."""
    r, c = piksel(lat, lon, (0, 0))
    yr, yc = yari_m / PIKSEL_M, yari_m / PIKSEL_M / np.cos(abs(lat) + yari_m / RM)
    r0, r1 = max(0, int(r - yr)), min(SATIR, int(r + yr) + 2)
    c0, c1 = max(0, int(c - yc)), min(SUTUN, int(c + yc) + 2)
    a = kes(r0, r1, c0, c1)
    a = cv2.GaussianBlur(a, (0, 0), HARITA_YUMUSATMA / PIKSEL_M)
    return a if cekim is None else a - cekim.geoit((r0, c0), a.shape), (r0, c0)


def yukseklik(H, kose, lat, lon):
    return map_coordinates(H, piksel(lat, lon, kose), order=1, mode="nearest")


# ---------------------------------------------------------------- yer, yol, ölçüm
def _iliskili(rng, n, boy, adim):
    """Birim sapmalı, boy ölçekli Gauss özilintili dizi."""
    s = boy / np.sqrt(2) / adim
    k = int(4 * s) + 1
    x = gaussian_filter1d(rng.standard_normal(n + 2 * k), s)[k:-k]
    return x * np.sqrt(2 * s * np.sqrt(np.pi))


def yol_uret(rng, arazi, e):
    """Sürülebilir rastgele yol: başlangıç, Dünya'ya göre (a, b) ve gerçek harita yüksekliği."""
    karo_sec("guney")
    g, k, bt, d = np.array(ARAZI[arazi]) * D2R
    n = int(UZUNLUK_KM[-1] * 1000 / ADIM)
    for _ in range(5000):
        lat = np.arcsin(rng.uniform(np.sin(g), np.sin(k)))
        lon = rng.uniform(bt, d)
        teta = np.arccos(np.clip(birim(lat, lon) @ e, -1, 1))
        if teta < 3 * D2R:               # Dünya tam tepede: yön ve fi tanımsızlaşıyor
            continue
        yon = rng.uniform(0, 2 * np.pi) + 30 * D2R * _iliskili(rng, n, 3000.0, ADIM)
        a = np.r_[0, np.cumsum(np.cos(yon))] * ADIM
        b = np.r_[0, np.cumsum(np.sin(yon))] * ADIM
        yk, yd = dunya_yonu(lat, lon, e)
        la, lo = yol_noktasi(lat, lon, yk, yd, a, b)
        r, c = piksel(la, lo, (0, 0))
        if r.min() < 5 or c.min() < 5 or r.max() > SATIR - 6 or c.max() > SUTUN - 6:
            continue
        r0, c0 = int(r.min()) - 4, int(c.min()) - 4
        H = kes(r0, int(r.max()) + 6, c0, int(c.max()) + 6)
        z = map_coordinates(cv2.GaussianBlur(H, (0, 0), HARITA_YUMUSATMA / PIKSEL_M), [r - r0, c - c0], order=1)
        if np.abs(np.diff(z)).max() / ADIM < EN_DIK:
            return dict(lat=lat, lon=lon, teta=teta, yon=yon, a=a, b=b, z=z, son=(la, lo))
    raise RuntimeError("sürülebilir yol bulunamadı")


def hata_kati(hata, ad):
    """hata bir sayı (bütün araç ve harita hataları) ya da {"yol", "yon", "egim", "gok", "harita"} -> kat sözlüğü (eksik: 1)."""
    return hata.get(ad, 1.0) if isinstance(hata, dict) else 1.0 if ad == "gok" else hata


EK_HATA = ("yon_kayma", "egim_iliski", "yol_iliski", "yon_yuruyus", "egim_sabit", "yokus")


def olc(rng, yol, hata=1.0, harita_hatasi=HARITA_HATASI):
    """Aracın kendi hesabı: Dünya'ya göre (a, b), alınan yol ve göreli yükseklik.

    hata sözlüğünde "bilinen" doğruysa araç hatalarının büyüklüğünü bilir ve oturtmadaki önselleri ona göre açar.
    Ek hatalar (ayrı rastgele sayılarla, ötekileri değiştirmez): "yon_kayma" 5 km'de biriken yön kayması
    (derece, 1 sigma), "egim_iliski" ve "yol_iliski" 500 m boyunca ilişkili eğim (derece) ve yol (oran) hatası, "yon_yuruyus"
    rastgele yürüyen yön (5 km'deki sapması, derece), "egim_sabit" yol boyunca sabit eğim (derece), "yokus" yokuş yukarı
    her derece için tekerleğin fazla saydığı yol (oran).
    """
    n = len(yol["yon"])
    h_yol, h_yon, h_egim, h_harita = (hata_kati(hata, q) for q in ("yol", "yon", "egim", "harita"))
    z = yol["z"] + h_harita * harita_hatasi * _iliskili(rng, n + 1, HATA_BOYU / 1.1774, ADIM)
    yon_s = np.hypot(YON_SABIT, EGIMOLCER / np.tan(yol["teta"]))
    d = ADIM * (1 + h_yol * (rng.normal(0, ORAN_SABIT) + rng.normal(0, ORAN_ADIM, n)))
    yon = yol["yon"] + h_yon * (rng.normal(0, yon_s) + rng.normal(0, YON_ADIM, n))
    dz = np.diff(z) * d / ADIM + d * h_egim * (rng.normal(0, EGIM_SABIT) + rng.normal(0, EGIM_ADIM, n))
    if isinstance(hata, dict) and any(hata.get(q) for q in EK_HATA):
        ek = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
        kay, e1, e2 = ek.standard_normal(), _iliskili(ek, n, 500.0, ADIM), _iliskili(ek, n, 500.0, ADIM)
        yuru, sabit = ek.standard_normal(n), ek.standard_normal()
        yon = yon + hata.get("yon_kayma", 0) * D2R * kay * np.arange(n) * ADIM / 5000
        yon = yon + hata.get("yon_yuruyus", 0) * D2R * np.cumsum(yuru) * np.sqrt(ADIM / 5000)
        d2 = d * (1 + hata.get("yol_iliski", 0) * e2) * (1 + hata.get("yokus", 0) * np.clip(np.diff(z) / ADIM / D2R, 0, None))
        dz = dz * d2 / d + d2 * D2R * (hata.get("egim_iliski", 0) * e1 + hata.get("egim_sabit", 0) * sabit)
        d = d2
    sifirdan = lambda x: np.r_[0, np.cumsum(x)][::ORNEK]
    k_yol, k_yon, k_egim = (max(q, 0.1) for q in (h_yol, h_yon, h_egim)) if isinstance(hata, dict) and hata.get("bilinen") else (1.0,) * 3
    return dict(a=sifirdan(d * np.cos(yon)), b=sifirdan(d * np.sin(yon)), s=sifirdan(d), m=sifirdan(dz), yon_s=yon_s * k_yon,
                oran_s=ORAN_SABIT * k_yol, egim_s=EGIM_SABIT * k_egim)


# ---------------------------------------------------------------- arama
def _egim_payi(s, egim_s):
    """Eğim teriminin ne kadarı serbest (önsel eğimölçer hatasına göre)."""
    S2 = ((s - s.mean()) ** 2).sum()
    return S2, S2 * egim_s ** 2 / (S2 * egim_s ** 2 + SIGMA ** 2)


def kaba_ara(H, kose, lat, lon, e, o, kesit, aday=ADAY, blok=256, cekim=None, maske=None, ek=None):
    """Her aday başlangıç için ölçülen profil ile harita profilinin farkı; uzunluk başına en iyi yerel çukurlar.

    Sabit fark ve (eğimölçer hatası ölçüsünde) doğrusal eğim serbesttir. ek: adayların maliyetine eklenen önsel ceza, m² (olasilik_denemesi.py).
    Döner: uzunluk -> (lat, lon, maliyet), süreler.
    """
    a, b, s, m = (np.float32(o[k]) for k in "absm")
    s_km = s / 1000
    en_iyi, sure = {k: [] for k in kesit}, dict.fromkeys(kesit, 0.0)
    for i in range(0, lat.shape[0], blok):
        for j in range(0, lat.shape[1], blok):
            t0 = time.perf_counter()
            la, lo = lat[i:i + blok, j:j + blok], lon[i:i + blok, j:j + blok]
            yk, yd = (np.float32(q) for q in dunya_yonu(la, lo, e, cekim))
            R0, C0 = (np.float32(q) for q in piksel(la, lo, kose))
            T, G = np.float32(np.tan(la) / 2), np.float32(1 / np.cos(la))
            h0 = cv2.remap(H, C0, R0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            t1, t2, t3 = (np.zeros_like(h0) for _ in range(3))
            for q in range(1, len(s)):
                n = (a[q] * yk + b[q] * yd) * np.float32(1 / RM)
                d = (a[q] * yd - b[q] * yk) * np.float32(1 / RM)
                r = cv2.remap(H, C0 + (d + 2 * n * d * T) * G * np.float32(PX_RAD), R0 - (n - d * d * T) * np.float32(PX_RAD),
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                r -= h0
                r -= m[q]
                t1 += r
                t2 += r * s_km[q]
                t3 += r * r
                for uz, son in kesit.items():
                    if son != q:
                        continue
                    ss = o["s"][:son + 1]
                    S2, w = _egim_payi(ss, o["egim_s"])
                    J = t3 - t1 * t1 / (son + 1) - (t2 * 1000 - t1 * ss.mean()) ** 2 * (w / S2)
                    if ek is not None:
                        J = J + ek[i:i + blok, j:j + blok]
                    if maske is not None:
                        J = np.where(maske[i:i + blok, j:j + blok], J, np.float32(1e12))
                    cukur = np.flatnonzero(((J <= cv2.erode(J, np.ones((5, 5), np.uint8))) & (J < 1e12)).ravel())
                    if len(cukur) > aday:
                        cukur = cukur[np.argpartition(J.ravel()[cukur], aday)[:aday]]
                    en_iyi[uz].append(np.c_[la.ravel()[cukur], lo.ravel()[cukur], J.ravel()[cukur]])
                    sure[uz] += time.perf_counter() - t0
    for uz in kesit:
        x = np.concatenate(en_iyi[uz])
        en_iyi[uz] = x[np.argsort(x[:, 2])[:aday]]
    return en_iyi, sure


def ince_oturt(H, kose, lat, lon, e, o, son, tekrar=20, cekim=None, yon0=None):
    """Adayları (yer, yol oranı, yön, sabit, eğim) üstünden birlikte oturtur. Sönümlü Gauss-Newton, bütün adaylar bir arada.

    yon0: adayların başlangıç yönü; verilirse yön bütünüyle serbesttir, önseli yoktur (yon_denemesi.py).
    Döner: maliyet, başlangıç (lat, lon), yolun sonu (lat, lon).
    """
    a, b, s, m = (o[k][:son + 1] for k in "absm")
    sk = s - s.mean()
    olcek = np.array([60.0, 60.0, o["oran_s"], o["yon_s"], SIGMA, o["egim_s"]])
    onsel = np.array([0, 0, 1.0, 1.0, 0, 1.0])
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    K = len(lat)

    def yer(p):
        la = lat + p[:, 0] * olcek[0] / RM
        return la, lon + p[:, 1] * olcek[1] / RM / np.cos(lat)

    def noktalar(p):
        la, lo = yer(p)
        yk, yd = dunya_yonu(la, lo, e, cekim)
        k, w = 1 + p[:, 2:3] * olcek[2], p[:, 3:4] * olcek[3]
        A, B = k * (a * np.cos(w) - b * np.sin(w)), k * (a * np.sin(w) + b * np.cos(w))
        return yol_noktasi(la[:, None], lo[:, None], yk[:, None], yd[:, None], A, B)

    def artik(p):
        h = yukseklik(H, kose, *noktalar(p))                     # yükseklik de yoldan toplandığı için aynı oranda ölçeklenir
        return (h - (1 + p[:, 2:3] * olcek[2]) * m - p[:, 4:5] * olcek[4] - p[:, 5:6] * olcek[5] * sk) / SIGMA

    p = np.zeros((K, 6))
    if yon0 is not None:
        p[:, 3], onsel[3] = np.asarray(yon0) / olcek[3], 0.0
    r = artik(p)
    p[:, 4] = r.mean(1) * SIGMA / olcek[4]
    r = artik(p)
    J = (r ** 2).sum(1) + (p ** 2 @ onsel)
    lam = np.full(K, 1e-2)
    G = np.empty((K, len(s), 6))
    G[:, :, 4], G[:, :, 5] = -olcek[4] / SIGMA, -olcek[5] * sk / SIGMA
    for _ in range(tekrar):
        for i, h in enumerate((0.5, 0.5, 0.25, 0.25)):
            dp = np.zeros(6)
            dp[i] = h
            G[:, :, i] = (artik(p + dp) - artik(p - dp)) / (2 * h)
        N = np.einsum("kni,knj->kij", G, G) + np.diag(onsel)
        g = np.einsum("kni,kn->ki", G, r) + p * onsel
        D = np.einsum("kii->ki", N)
        N2 = N + (lam[:, None] * D + 1e-9)[:, :, None] * np.eye(6)
        yeni = p - np.clip(np.linalg.solve(N2, g[:, :, None])[:, :, 0], -3, 3)
        r2 = artik(yeni)
        J2 = (r2 ** 2).sum(1) + (yeni ** 2 @ onsel)
        iyi = J2 < J
        p[iyi], r[iyi], J[iyi] = yeni[iyi], r2[iyi], J2[iyi]
        lam = np.where(iyi, lam / 4, lam * 6).clip(1e-6, 1e4)
    la, lo = noktalar(p)
    return J, yer(p), (la[:, -1], lo[:, -1])


def iki_asama(serit, genis, n):
    """Şerit ile geniş aramayı birleştirir. Döner: (seçilen, geniş arama yapıldı mı).

    1. Şeritteki en iyi yer yeterince iyi oturuyorsa kabul edilir, geniş arama hiç yapılmaz.
    2. Oturmuyorsa geniş alandaki en iyi yer ancak şeridin önceliğini geçecek kadar iyiyse seçilir. Öncelik, birim alana
       düşen olasılıkların oranıdır (şerit gerçek yeri KAPSAMA^2 olasılıkla içerir). Gürültünün büyüklüğü bilinmediği
       için uyumlar n ln(maliyet) ile karşılaştırılır.
    """
    if not np.isfinite(serit["hata_m"]):                         # görüntü bütünüyle yanlış yön vermiş, şerit karonun dışında
        return genis, True
    if serit["maliyet"] <= UYUM_SINIRI[serit["uzunluk_km"]] * n:
        return serit, False
    p = KAPSAMA ** 2
    oncelik = 2 * np.log(p / serit["alan_km2"] / ((1 - p) / genis["alan_km2"]))
    return (genis if n * np.log(serit["maliyet"] / genis["maliyet"]) > oncelik else serit), True


# ---------------------------------------------------------------- tek deneme
def deneme(tohum, arazi, dunya, hata=1.0, harita_hatasi=HARITA_HATASI, genis=True, aday=ADAY, uret=None, sira=None,
           uzunluk=UZUNLUK_KM, cekim=None):
    """Bir yer ve yol için şerit içi, geniş ve iki aşamalı arama. dunya: serit_calistir.dunya_tablosu çıktısı.

    uret(rng, arazi, e) verilirse yol oradan gelir (nac_sinama.py); sira o zaman tohumun ikinci sayısıdır. Yolun boyu
    uzunluk[-1] km olmalı. genis="gerekirse": geniş arama yalnız iki aşamalı arama isterse yapılır, kendi satırı yazılmaz.
    cekim: (gerçek, düzeltme) çekül sapması, cekim.alan katmanları; düzeltme None ise araç sapmayı bilmez.
    """
    rng = np.random.default_rng([tohum, list(ARAZI).index(arazi) if sira is None else sira])
    d = dunya["satir"][rng.integers(len(dunya["satir"]))]
    e = np.array(d["e"])
    yol = (uret or yol_uret)(rng, arazi, e)
    sapma = duzeltme = None
    if cekim:                                                    # yükseklik ve yön, çekül doğrultusuna göre ölçülür
        from cekim import alan
        sapma, duzeltme = (None if q is None else alan(q) for q in cekim)
        (k0, d0), (k1, d1) = (dunya_yonu(yol["lat"], yol["lon"], e, q) for q in (None, sapma))
        yol = dict(yol, z=yol["z"] - sapma(*yol["son"])[2], yon=yol["yon"] + np.arctan2(d1 * k0 - k1 * d0, k1 * k0 + d1 * d0))
    o = olc(rng, yol, hata, harita_hatasi)
    kesit = {uz: int(round(uz * 1000 / ADIM / ORNEK)) for uz in uzunluk}

    # Dünya görüntüsünün verdiği yer: ilk denemenin gerçek görüntü hataları + eğimölçer
    # sapma varsa gözlem görünen yeri verir; şerit, aracın düzeltmesine göre aynı görünen yere düşen yerlerdir
    u, v = kutupsal(e)

    def kutup(cekim):
        c = birim(*gorunen_yer(yol["lat"], yol["lon"], cekim))
        return yol["teta"] if cekim is None else np.arccos(c @ e), np.arctan2(c @ v, c @ u)
    (teta_g, fi_g), (teta, fi) = kutup(sapma), kutup(duzeltme)
    egimolcer = EGIMOLCER * hata_kati(hata, "gok")                # şerit de bu hataya göre genişler
    teta_o = teta_g - d["dar_km"] * 1000 / RM + rng.normal(0, egimolcer)
    fi_hata = d["donme"] + rng.normal(0, egimolcer) / np.sin(teta) + np.arctan2(np.sin(fi_g - fi), np.cos(fi_g - fi))
    z = 2.2414                                                   # iki yanlı %97,5
    yt = z * np.hypot(egimolcer, 200 / RM)
    yf = np.hypot(dunya["donme_ust"], z * egimolcer / np.sin(teta_o))
    icinde = abs(teta_o - teta) < yt and abs(fi_hata) < yf
    ortak = dict(arazi=arazi, tohum=tohum, enlem=yol["lat"] / D2R, boylam=yol["lon"] / D2R, dunya_yuksekligi=90 - yol["teta"] / D2R,
                 profil_std_m=float(np.std(yol["z"])), serit_icinde=bool(icinde),
                 dunya_hatasi_km=float(np.hypot(teta_o - teta, np.sin(teta) * fi_hata) * RM / 1000))
    satirlar = []

    def yaz(yontem, H, kose, adaylar, sure, alan):
        for uz, son in kesit.items():
            gercek = tuple(q[son * ORNEK] for q in yol["son"])
            t0 = time.perf_counter()
            x = adaylar[uz]
            J, bas, bit = ince_oturt(H, kose, x[:, 0], x[:, 1], e, o, son, cekim=duzeltme)
            i = int(np.argmin(J))
            uzak = uzaklik((bas[0], bas[1]), (bas[0][i], bas[1][i])) > 500
            t1 = time.perf_counter()
            Jg = ince_oturt(H, kose, [yol["lat"]], [yol["lon"]], e, o, son, cekim=duzeltme)[0][0]       # yalnız tanı için
            satirlar.append(dict(ortak, yontem=yontem, uzunluk_km=uz, alan_km2=alan, hata_m=float(uzaklik((bit[0][i], bit[1][i]), gercek)),
                                 maliyet=float(J[i]), ikinci_fark=float(J[uzak].min() - J[i]) if uzak.any() else np.nan,
                                 gercek_maliyet=float(Jg), sure_s=sure[uz] + t1 - t0))

    adim = ARAMA_ADIMI * PIKSEL_M
    # şerit: teta x fi yay parçası
    var = abs(fi_hata) < 15 * D2R and abs(teta_o - teta) < 1 * D2R
    if var:
        t = teta_o + np.arange(-yt, yt + adim / RM, adim / RM)
        f = fi + fi_hata + np.arange(-yf, yf + adim / RM, adim / RM / np.sin(teta_o))
        T, F = np.meshgrid(t, f, indexing="ij")
        P = np.cos(T)[..., None] * e + np.sin(T)[..., None] * (np.cos(F)[..., None] * u + np.sin(F)[..., None] * v)
        la, lo = gercek_yer(np.arcsin(P[..., 2]), np.arctan2(P[..., 1], P[..., 0]), duzeltme)
        r, k = piksel(la, lo, (0, 0))
        ortak["karo_disi"] = float(np.mean((r < 0) | (r > SATIR - 1) | (k < 0) | (k > SUTUN - 1)))   # tanı: haritasız kalan şerit payı
        var = ortak["karo_disi"] < 1
    if var:
        ol, ob = (la.min() + la.max()) / 2, (lo.min() + lo.max()) / 2
        yari = RM * max(np.ptp(la), np.ptp(lo)) / 2 + uzunluk[-1] * 1100 + 1000
        H, kose = harita_kes(ol, ob, yari, duzeltme)
        yaz("serit", H, kose, *kaba_ara(H, kose, la, lo, e, o, kesit, aday, cekim=duzeltme), 4 * yt * yf * np.sin(teta_o) * RM ** 2 / 1e6)
    else:                                                        # görüntü tamamen yanlış yön verdi: şerit başka yerde
        for uz in kesit:
            satirlar.append(dict(ortak, yontem="serit", uzunluk_km=uz, hata_m=np.inf))
    if genis == "gerekirse" and all(x.get("maliyet", np.inf) <= UYUM_SINIRI[x["uzunluk_km"]] * (kesit[x["uzunluk_km"]] + 1) for x in satirlar):
        satirlar += [dict(x, yontem="iki_asama", genisledi=False, secilen="serit") for x in satirlar]
    elif genis:
        y = GENIS_KM * 500 / RM
        pay = y + (uzunluk[-1] * 1100 + 1000) / RM
        ol = karoda_tut(yol["lat"] + rng.uniform(-.9, .9) * y, pay)
        yb, pb = y / np.cos(ol), pay / np.cos(abs(ol) + pay)
        ob = np.clip(yol["lon"] + rng.uniform(-.9, .9) * yb, pb, 45 * D2R - pb)
        H, kose = harita_kes(ol, ob, pay * RM, duzeltme)
        la = np.arange(ol + y, ol - y, -ARAMA_ADIMI / PX_RAD)
        lo = np.arange(ob - yb, ob + yb, ARAMA_ADIMI / PX_RAD)
        la, lo = np.meshgrid(la, lo, indexing="ij")
        yaz("genis", H, kose, *kaba_ara(H, kose, la, lo, e, o, kesit, aday, cekim=duzeltme), GENIS_KM ** 2)
        bul = {(x["yontem"], x["uzunluk_km"]): x for x in satirlar}
        for uz, son in kesit.items():
            s, g = bul["serit", uz], bul["genis", uz]
            secilen, genisledi = iki_asama(s, g, son + 1)
            satirlar.append(dict(secilen, yontem="iki_asama", genisledi=genisledi, secilen=secilen["yontem"],
                                 sure_s=s.get("sure_s", 0.0) + (g["sure_s"] if genisledi else 0.0)))
    return [x for x in satirlar if genis != "gerekirse" or x["yontem"] != "genis"]
