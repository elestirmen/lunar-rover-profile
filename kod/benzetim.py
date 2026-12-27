"""Tek Dünya görüntüsü + eğimölçer ile Ay yüzeyinde konum kestirimi: benzetim çekirdeği.

Akış: rastgele yer ve tarih seç -> bulutlu Dünya görüntüsü üret -> bulutsuz modelle
eşleştirip diskin merkezini ve dönüklüğünü bul -> düşey yönle birleştir -> enlem/boylam.

Uzunluklar km, açılar aksi yazılmadıkça radyan. Konumlar Ay merkezli, ICRF eksenli.
"""
import os

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize_scalar

cv2.setNumThreads(1)  # her süreç tek iş parçacığı kullanır; paralellik calistir.py'de

RM = 1737.4                      # Ay yarıçapı
A, B = 6378.137, 6356.752        # Dünya elipsoidi (WGS84)
D2R = np.pi / 180
BULUT_ALBEDO, PUS, ORT_BULUT = 0.60, 0.07, 0.60
GAUSS_N = 160                    # bulut gürültü küpünün kenarı

# kamera adı: (görüntüde Dünya'nın çapı [piksel], üst örnekleme)
KAMERALAR = {"genis": (30, 10), "orta": (90, 5), "dar": (390, 2)}

_S = {}                          # her süreçte bir kez doldurulan veriler


# ---------------------------------------------------------------- hazırlık
def hazirla():
    """Efemeris, yüzey haritası ve bulut küplerini yükler (süreç başına bir kez)."""
    if _S:
        return
    import mpl_toolkits.basemap_data as bd
    from skyfield.api import load, load_file
    from skyfield.framelib import itrs
    from skyfield_data import get_skyfield_data_path

    eph = load_file(os.path.join(get_skyfield_data_path(), "de421.bsp"))
    ts = load.timescale(builtin=True)
    _S.update(E=eph["earth"], M=eph["moon"], S=eph["sun"], ts=ts, itrs=itrs)
    _S["jd0"] = ts.utc(2027, 1, 1).tdb

    img = cv2.imread(os.path.join(list(bd.__path__)[0], "bmng.jpg"))  # Blue Marble, bulutsuz
    s = (img[..., ::-1] / 255.0).astype(np.float32)
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).astype(np.float32)
    yuzey = (0.25 * lin[..., 0] + 0.55 * lin[..., 1] + 0.20 * lin[..., 2]).astype(np.float32)
    yuzey = cv2.resize(yuzey, (1440, 720), interpolation=cv2.INTER_AREA)
    _S["yuzey"] = np.concatenate([yuzey[:, -4:], yuzey, yuzey[:, :4]], 1)

    n = GAUSS_N
    rng = np.random.default_rng(1)
    k = (np.fft.fftfreq(n)[:, None, None] ** 2 + np.fft.fftfreq(n)[None, :, None] ** 2
         + np.fft.rfftfreq(n)[None, None, :] ** 2)
    k[0, 0, 0] = 1
    genlik = (k + (1 / 60) ** 2) ** (-3.4 / 4)
    kupler = []
    for _ in range(4):
        v = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n, n, n))) * genlik, s=(n, n, n), axes=(0, 1, 2))
        kupler.append(((v - v.mean()) / v.std()).astype(np.float32))
    _S["kupler"] = kupler


# ---------------------------------------------------------------- geometri
def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0, 0], [0, c, s], [0, -s, c]])


def ay_yonelimi(jd):
    """ICRF -> Ay'a bağlı eksenler (IAU/WGCCRE serisi)."""
    d = jd - 2451545.0
    T = d / 36525
    E = np.array([125.045 - 0.0529921 * d, 250.089 - 0.1059842 * d, 260.008 + 13.0120009 * d,
                  176.625 + 13.3407154 * d, 357.529 + 0.9856003 * d, 311.589 + 26.4057084 * d,
                  134.963 + 13.0649930 * d, 276.617 + 0.3287146 * d, 34.226 + 1.7484877 * d,
                  15.134 - 0.1589763 * d, 119.743 + 0.0036096 * d, 239.961 + 0.1643573 * d,
                  25.053 + 12.9590088 * d]) * D2R
    s, c = np.sin(E), np.cos(E)
    ra = (269.9949 + 0.0031 * T - 3.8787 * s[0] - 0.1204 * s[1] + 0.0700 * s[2] - 0.0172 * s[3]
          + 0.0072 * s[5] - 0.0052 * s[9] + 0.0043 * s[12])
    de = (66.5392 + 0.0130 * T + 1.5419 * c[0] + 0.0239 * c[1] - 0.0278 * c[2] + 0.0068 * c[3]
          - 0.0029 * c[5] + 0.0009 * c[6] + 0.0008 * c[9] - 0.0009 * c[12])
    W = (38.3213 + 13.17635815 * d - 1.4e-12 * d * d + 3.5610 * s[0] + 0.1208 * s[1] - 0.0642 * s[2]
         + 0.0158 * s[3] + 0.0252 * s[4] - 0.0066 * s[5] - 0.0047 * s[6] - 0.0046 * s[7] + 0.0028 * s[8]
         + 0.0052 * s[9] + 0.0040 * s[10] + 0.0019 * s[11] - 0.0044 * s[12])
    return Rz(W * D2R) @ Rx((90 - de) * D2R) @ Rz((90 + ra) * D2R)


def geometri(jd):
    """(Dünya konumu, Güneş konumu, Ay yönelimi, Dünya yönelimi)"""
    t = _S["ts"].tdb_jd(jd)
    m = _S["M"].at(t)
    return ((_S["E"].at(t) - m).position.km, (_S["S"].at(t) - m).position.km,
            ay_yonelimi(jd), _S["itrs"].rotation_at(t))


def gozlemci(lat, lon, RMi):
    v = RM * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return RMi.T @ v


def rastgele_durum(rng, en_az_yukseklik=5, en_az_aydinlik=0.03):
    """Dünya'nın ufkun üstünde göründüğü rastgele bir yer ve tarih (2027-2032)."""
    while True:
        jd = _S["jd0"] + rng.uniform(0, 6 * 365.25)
        rE, rS, RMi, RE = geometri(jd)
        lat = np.arcsin(rng.uniform(-1, 1))
        lon = rng.uniform(-np.pi, np.pi)
        O = gozlemci(lat, lon, RMi)
        yukari = O / np.linalg.norm(O)
        L = rE - O
        el = np.degrees(np.arcsin(yukari @ L / np.linalg.norm(L)))
        if el < en_az_yukseklik:
            continue
        e2m = -(rE - O) / np.linalg.norm(rE - O)
        e2s = (rS - rE) / np.linalg.norm(rS - rE)
        aydinlik = (1 + e2m @ e2s) / 2
        if aydinlik < en_az_aydinlik:
            continue
        return dict(jd=jd, lat=lat, lon=lon, el=el, ill=aydinlik, g=(rE, rS, RMi, RE), O=O)


# ---------------------------------------------------------------- görüntü üretimi
def _rastgele_donme(rng):
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rastgele_bulut(rng):
    return (_S["kupler"][rng.integers(4)], _rastgele_donme(rng), rng.uniform(0, GAUSS_N, 3), rng.normal(0, 0.35, 2))


def _yuzey_albedo(lat, lon):
    return map_coordinates(_S["yuzey"], np.stack([np.clip((90 - lat) / 180 * 720 - 0.5, 0, 719),
                                                  (lon + 180) / 360 * 1440 - 0.5 + 4]), order=1, mode="nearest")


def bakis_eksenleri(O, rE, RE):
    """Görüntü eksenleri: z Dünya'ya, -y Dünya'nın kuzeyine bakar."""
    L = rE - O
    D = np.linalg.norm(L)
    z = L / D
    kutup = RE.T @ np.array([0, 0, 1.0])
    u = kutup - z * (kutup @ z)
    u /= np.linalg.norm(u)
    return np.cross(z, u), -u, z, D


def dunya_ciz(O, rE, rS, RE, ifov, yari, ss, donme=0.0, kayma=(0.0, 0.0), bulut=None):
    """Dünya görüntüsü. bulut=None ise eşleştirmede kullanılan bulutsuz model çizilir."""
    x, y, z, D = bakis_eksenleri(O, rE, RE)
    N = (2 * yari + 1) * ss
    g = (np.arange(N) + 0.5) / ss - yari - 0.5
    U, V = np.meshgrid(g - kayma[0], g - kayma[1])
    c, s_ = np.cos(donme), np.sin(donme)
    a = ((c * U - s_ * V) * ifov).ravel()
    b = ((s_ * U + c * V) * ifov).ravel()
    ok = (a * a + b * b) < (1.02 * A / D) ** 2
    a, b = a[ok], b[ok]
    Rl = RE @ (z[:, None] + x[:, None] * a + y[:, None] * b)
    ol = RE @ (O - rE)
    sc = np.array([1 / A, 1 / A, 1 / B])
    Rl = Rl * sc[:, None]
    o2 = ol * sc
    aa = (Rl ** 2).sum(0)
    bb = o2 @ Rl
    disc = bb * bb - aa * (o2 @ o2 - 1)
    hit = disc > 0
    out = np.zeros(N * N, np.float32)
    idx = np.flatnonzero(ok)[hit]
    t = (-bb[hit] - np.sqrt(disc[hit])) / aa[hit]
    P = o2[:, None] + Rl[:, hit] * t
    nrm = P * sc[:, None]
    nrm /= np.sqrt((nrm ** 2).sum(0))
    gunes = RE @ (rS - rE)
    gunes /= np.linalg.norm(gunes)
    mu0 = np.clip(gunes @ nrm, 0, None)
    lit = mu0 > 0
    P, nrm, idx, mu0 = P[:, lit], nrm[:, lit], idx[lit], mu0[lit]
    lat = np.degrees(np.arcsin(np.clip(nrm[2], -1, 1)))
    lon = np.degrees(np.arctan2(P[1], P[0]))
    alb = _yuzey_albedo(lat, lon)
    if bulut is None:
        ort, balb = ORT_BULUT, BULUT_ALBEDO
    else:
        kup, Rc, o3, z1 = bulut
        f = map_coordinates(kup, (Rc @ P) * 48 + o3[:, None], order=1, mode="grid-wrap")
        f = f + z1[0] * np.cos(np.radians(6 * lat)) + z1[1] * np.cos(np.radians(3 * lat))
        ort = 1 / (1 + np.exp(-(f + 0.35) * 3.0))
        balb = BULUT_ALBEDO * (0.90 + 0.25 * np.tanh(f))
    out[idx] = ((alb * (1 - ort) + balb * ort + PUS) * mu0).astype(np.float32)
    im = out.reshape(N, N)
    im = cv2.GaussianBlur(im, (0, 0), 0.7 * ss)
    return cv2.resize(im, (N // ss, N // ss), interpolation=cv2.INTER_AREA)


def kamera_ayari(ad):
    cap, ss = KAMERALAR[ad]
    return 1.9 * D2R / cap, int(cap * 0.62) + 3, ss


def gozlem_uret(durum, kamera, rng, bulutlu=True, gurultu=0.01):
    """Kameranın gördüğü görüntü ve gerçek dönme/kayma."""
    ifov, yari, ss = kamera_ayari(kamera)
    rE, rS, _, RE = durum["g"]
    donme = rng.uniform(-np.pi, np.pi)
    kayma = rng.uniform(-3, 3, 2)
    im = dunya_ciz(durum["O"], rE, rS, RE, ifov, yari + 4, ss, donme, kayma, rastgele_bulut(rng) if bulutlu else None)
    tepe = np.quantile(im[im > 0], 0.99)
    if gurultu > 0:
        im = im / tepe * 200
        im = im + rng.normal(0, gurultu * 200, im.shape)
        im = np.round(np.clip(im, 0, 255)) / 200 * tepe
    x, y, z, _ = bakis_eksenleri(durum["O"], rE, RE)
    return im.astype(np.float32), dict(donme=donme, kayma=kayma, eksen=np.array([x, y, z]))


# ---------------------------------------------------------------- eşleştirme
def _sik(im, k):
    return np.tanh(np.clip(im, 0, None) / k).astype(np.float32)


# "sinir": aydınlık/karanlık sınırını öne çıkarır, bulut kontrastını bastırır.
# "doku" : dolun Dünya'da sınır kalmadığı için kıta dokusuna bakar.
DONUSUM = {"sinir": lambda im: _sik(im, 0.01), "doku": lambda im: np.sqrt(np.clip(im, 0, None))}


def _W(aci, mrk, h):
    c, s = np.cos(aci), np.sin(aci)
    return np.array([[c, -s, mrk[0] - (c * h - s * h)], [s, c, mrk[1] - (s * h + c * h)]], np.float32)


def _kaba(obs, tmp, cap):
    """360 derece kaba dönme araması."""
    f = min(1.0, 48 / cap)
    o = cv2.resize(obs, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    t = cv2.resize(tmp, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    pad = max(3, int(8 * f) + 3)
    op = cv2.copyMakeBorder(o, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    ct = (t.shape[1] - 1) / 2
    best = (-9,)
    for th in np.arange(-180, 180, 4.0):
        w = cv2.warpAffine(t, cv2.getRotationMatrix2D((ct, ct), th, 1.0), t.shape[::-1], flags=cv2.INTER_LINEAR)
        _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(op, w, cv2.TM_CCOEFF_NORMED))
        if mx > best[0]:
            best = (mx, th, (loc[0] - pad + ct + 0.5) / f - 0.5, (loc[1] - pad + ct + 0.5) / f - 0.5)
    return best


def eslestir(obs, tmp, h, cap, ilk=None, donme_olcutu="sinir"):
    """Görüntüyü modele oturtur; (dönme açısı, disk merkezi [piksel]) döndürür."""
    oa, ta = DONUSUM["sinir"](obs), DONUSUM["sinir"](tmp)
    ob, tb = DONUSUM[donme_olcutu](obs), DONUSUM[donme_olcutu](tmp)
    if ilk is None:
        _, th, cx, cy = _kaba(ob, tb - tb.min(), cap)
        aci, mrk, aralik = -np.radians(th), np.array([cx, cy]), 0.2
    else:
        aci, mrk, aralik = ilk[0], np.array(ilk[1:]), 0.05
    yy, xx = np.mgrid[: tmp.shape[0], : tmp.shape[1]] - h
    m = np.hypot(xx, yy) < cap * 0.56
    tv = tb[m]
    tv = (tv - tv.mean()) / tv.std()

    def donme_bul(aci, mrk, aralik, npt=31):
        def f(da):
            w = cv2.warpAffine(ob, _W(aci + da, mrk, h), tmp.shape[::-1],
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[m]
            return -((w - w.mean()) @ tv) / (w.std() * len(tv) + 1e-9)
        g = np.linspace(-aralik, aralik, npt)
        j = int(np.argmin([f(a) for a in g]))
        st = g[1] - g[0]
        return aci + minimize_scalar(f, bounds=(g[j] - st, g[j] + st), method="bounded", options=dict(xatol=2e-6)).x

    def merkez_bul(aci, mrk):
        c, s = np.cos(aci), np.sin(aci)
        w = cv2.warpAffine(oa, _W(aci, mrk, h), tmp.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        try:
            _, T = cv2.findTransformECC(ta, w, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION,
                                        (3, 100, 1e-7), None, 1)
        except cv2.error:
            return mrk
        d = np.clip(T[:, 2], -cap / 8, cap / 8)
        return mrk + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])

    for _ in range(4 if ilk is None else 3):
        mrk = merkez_bul(aci, mrk)
        aci = donme_bul(aci, mrk, aralik)
        aralik *= 0.5
    return aci, merkez_bul(aci, mrk)


def tutum(aci, mrk, eksen, yari, ifov):
    """Dönme ve merkezden kamera tutumu (satırlar: kamera eksenleri, ICRF)."""
    x, y, z = eksen
    c, s = np.cos(-aci), np.sin(-aci)
    Bm = np.array([c * x + s * y, -s * x + c * y, z])
    e = np.array([(mrk[0] - yari) * ifov, (mrk[1] - yari) * ifov, 1.0])
    e /= np.linalg.norm(e)
    k = np.cross([0, 0, 1.0], e)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + K + K @ K / (1 + e[2])) @ Bm


# ---------------------------------------------------------------- tek deneme
def deneme(tohum, kamera, bulutlu=True, gurultu=0.01):
    """Bir rastgele yer/tarih için görüntü kaynaklı konum hatası (eğimölçer hatası yok).

    hata_dunya_yonu_km : Dünya'nın alt noktasına doğru (dar eksen)
    hata_yan_km        : ona dik (uzun eksen)
    """
    hazirla()
    rng = np.random.default_rng(tohum)
    durum = rastgele_durum(rng)
    olcut = "sinir" if durum["ill"] < 0.95 else "doku"   # evre saatten bilinir, gerçeğe bakmaz
    ifov, yari, ss = kamera_ayari(kamera)
    cap = KAMERALAR[kamera][0]
    ho = yari + 4
    rE, rS, RMi, RE = durum["g"]
    obs, ger = gozlem_uret(durum, kamera, rng, bulutlu, gurultu)
    Rt = tutum(-ger["donme"], np.array([ho, ho]) + ger["kayma"], ger["eksen"], ho, ifov)
    dusey = Rt @ (durum["O"] / RM)                       # eğimölçerin kamera ekseninde verdiği yukarı yön
    O = rE / np.linalg.norm(rE) * RM                     # ilk tahmin: Dünya'nın tam altındaki nokta
    ilk = None
    for _ in range(2):
        tmp = dunya_ciz(O, rE, rS, RE, ifov, yari, ss)
        aci, mrk = eslestir(obs, tmp, yari, cap, ilk, olcut)
        ilk = (aci, *mrk)
        for _ in range(4):                               # gözlemcinin yeri değişince bakış yönü de değişir
            x, y, z, _d = bakis_eksenleri(O, rE, RE)
            up = tutum(aci, mrk, (x, y, z), ho, ifov).T @ dusey
            O = up / np.linalg.norm(up) * RM
    v, w = durum["O"] / RM, O / RM
    e = rE - durum["O"]
    e /= np.linalg.norm(e)
    rad = e - v * (e @ v)
    rad /= np.linalg.norm(rad)
    yan = np.cross(v, rad)
    aralik = np.arccos(np.clip(v @ w, -1, 1))
    d = w - v * (v @ w)
    d = d / max(np.linalg.norm(d), 1e-15) * aralik * RM
    sd = (rS - durum["O"]) / np.linalg.norm(rS - durum["O"])
    sar = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    return dict(
        kamera=kamera, tohum=tohum, jd_tdb=durum["jd"], enlem=np.degrees(durum["lat"]), boylam=np.degrees(durum["lon"]),
        dunya_yuksekligi=durum["el"], dunya_aydinligi=durum["ill"], gunes_yuksekligi=np.degrees(np.arcsin(sd @ v)),
        gunes_dunya_acisi=np.degrees(np.arccos(np.clip(sd @ e, -1, 1))),
        donme_hatasi_der=np.degrees(sar(-aci - ger["donme"])),
        merkez_x_hatasi_ys=np.degrees((mrk[0] - ho - ger["kayma"][0]) * ifov) * 3600,
        merkez_y_hatasi_ys=np.degrees((mrk[1] - ho - ger["kayma"][1]) * ifov) * 3600,
        hata_dunya_yonu_km=d @ rad, hata_yan_km=d @ yan)
