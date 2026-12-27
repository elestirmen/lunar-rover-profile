"""Yer sabit uydu tam disk görüntülerini okur: GOES ABI L1b (netCDF) ve Himawari AHI (HSD, on bz2 parçası).

oku(uydu, zaman, kucult) -> Disk: yansıtma (güneş yüksekliğine bölünmemiş, 0-1) ve enlem/boylamdan görüntü noktasına geçiş.
h5py ister (requirements-data.txt).
"""
import bz2
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).parent.parent / "veri" / "uydu"


@dataclass
class Disk:
    uydu: str
    zaman: str
    r: np.ndarray            # yansıtma; uzay ve boş noktalar NaN
    lon0: float              # uydunun boylamı, derece
    H: float                 # uydunun Dünya merkezine uzaklığı, m
    a: float                 # elipsoit yarı eksenleri, m
    b: float
    x0: float                # tarama açısı = x0 + dx * sütun (radyan); satır için y0, dy
    dx: float
    y0: float
    dy: float
    goes: bool               # iki uydunun tarama açısı tanımı farklı

    def nokta(self, lat, lon):
        """Enlem, boylam (derece) -> satır, sütun (küsuratlı), uydunun o noktadaki yüksekliğinin sinüsü. Görünmeyende NaN."""
        f, l = np.radians(lat), np.radians(lon - self.lon0)
        fc = np.arctan((self.b / self.a) ** 2 * np.tan(f))
        rc = self.b / np.sqrt(1 - (1 - (self.b / self.a) ** 2) * np.cos(fc) ** 2)
        X, Y, Z = rc * np.cos(fc) * np.cos(l), rc * np.cos(fc) * np.sin(l), rc * np.sin(fc)
        sx = self.H - X
        d = np.sqrt(sx ** 2 + Y ** 2 + Z ** 2)
        mu = (np.cos(f) * np.cos(l) * sx - np.cos(f) * np.sin(l) * Y - np.sin(f) * Z) / d
        if self.goes:
            x, y = np.arcsin(Y / d), np.arctan(Z / sx)
        else:
            x, y = np.arctan(Y / sx), np.arcsin(Z / d)
        g = mu > 0
        return np.where(g, (y - self.y0) / self.dy, np.nan), np.where(g, (x - self.x0) / self.dx, np.nan), np.where(g, mu, np.nan)


def kucult_ort(a, k):
    n, m = a.shape[0] // k, a.shape[1] // k
    return a[:n * k, :m * k].reshape(n, k, m, k).mean((1, 3)) if k > 1 else a


def goes(yol, k):
    import h5py
    with h5py.File(yol) as f:
        v = f["Rad"]
        ham, dolgu = v[:], v.attrs["_FillValue"][0]
        r = ham.astype(np.float32) * v.attrs["scale_factor"][0] + v.attrs["add_offset"][0]
        r[ham == dolgu] = np.nan
        r *= f["kappa0"][()]
        p = f["goes_imager_projection"].attrs
        x, y = (float(f[e].attrs["add_offset"][0]) for e in "xy")
        dx, dy = (float(f[e].attrs["scale_factor"][0]) for e in "xy")
        lon0, a, b, h = (float(p[q][0]) for q in ("longitude_of_projection_origin", "semi_major_axis", "semi_minor_axis", "perspective_point_height"))
    return dict(r=kucult_ort(r, k), lon0=lon0, H=h + a, a=a, b=b, x0=x + dx * (k - 1) / 2, dx=dx * k, y0=y + dy * (k - 1) / 2, dy=dy * k, goes=True)


def parca(yol):
    """HSD parçası: başlık blokları (tür, uzunluk) ardışıktır; 2 boyut, 3 izdüşüm, 5 kalibrasyon, 7 parça bilgisi."""
    d = bz2.decompress(yol.read_bytes())
    B, i = {}, 0
    toplam = struct.unpack_from("<H", d, 3)[0]
    for _ in range(toplam):
        n, u = struct.unpack_from("<BH", d, i)
        B[n] = i
        i += u
    sut, sat = struct.unpack_from("<HH", d, B[2] + 5)
    lon0, cfac, lfac, coff, loff, H, a, b = struct.unpack_from("<dIIffddd", d, B[3] + 3)
    _, _, _, bos, disi, egim, sabit = struct.unpack_from("<HdHHHdd", d, B[5] + 3)
    alb = struct.unpack_from("<d", d, B[5] + 3 + 2 + 8 + 2 + 2 + 2 + 8 + 8)[0]
    ilk = struct.unpack_from("<H", d, B[7] + 5)[0]
    ham = np.frombuffer(d, "<u2", sut * sat, i).reshape(sat, sut)
    r = (ham.astype(np.float32) * egim + sabit) * alb
    r[(ham == bos) | (ham == disi)] = np.nan
    return ilk, r, (lon0, cfac, lfac, coff, loff, H * 1e3, a * 1e3, b * 1e3)


def himawari(yollar, k):
    with ThreadPoolExecutor(5) as h:
        P = sorted(h.map(parca, yollar), key=lambda p: p[0])
    lon0, cfac, lfac, coff, loff, H, a, b = P[0][2]
    dx, dy = np.radians(2 ** 16 / cfac), -np.radians(2 ** 16 / lfac)            # satırlar kuzeyden güneye
    return dict(r=kucult_ort(np.vstack([p[1] for p in P]), k), lon0=lon0, H=H, a=a, b=b, x0=(1 - coff + (k - 1) / 2) * dx, dx=dx * k,
                y0=(1 - loff + (k - 1) / 2) * dy, dy=dy * k, goes=False)


def oku(uydu, zaman, kucult=4):
    """zaman: 2021-01-06T10:30Z biçiminde (sonuclar/uydu_adaylari.csv)."""
    y, a, g, s, d = re.fullmatch(r"(\d+)-(\d+)-(\d+)T(\d+):(\d+)Z", zaman).groups()
    if uydu.startswith("GOES"):
        gun = (np.datetime64(f"{y}-{a}-{g}") - np.datetime64(f"{y}-01-01")).astype(int) + 1
        yol, = (KLASOR / uydu).glob(f"*_s{y}{gun:03d}{s}{d}*.nc")
        o = goes(yol, kucult)
    else:
        o = himawari(sorted((KLASOR / uydu).glob(f"HS_H08_{y}{a}{g}_{s}{d}_*.bz2")), kucult)
    return Disk(uydu=uydu, zaman=zaman, **o)


def tarama(uydu, zaman):
    """Görüntü tek karede çekilmez, kuzeyden güneye taranır (yaklaşık 9,5 dakika). Döner: satır numaraları (0 tabanlı, tam
    çözünürlük) ve o satırların zamanı (adı geçen zamandan saniye). GOES'te yalnız başlangıç ve bitiş var, arası doğrusal."""
    y, a, g, s, d = re.fullmatch(r"(\d+)-(\d+)-(\d+)T(\d+):(\d+)Z", zaman).groups()
    if uydu.startswith("GOES"):
        import h5py
        gun = (np.datetime64(f"{y}-{a}-{g}") - np.datetime64(f"{y}-01-01")).astype(int) + 1
        yol, = (KLASOR / uydu).glob(f"*_s{y}{gun:03d}{s}{d}*.nc")
        with h5py.File(yol) as f:
            t = f["time_bounds"][:] - (np.datetime64(zaman.rstrip("Z")) - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "s")
            return np.array([0.0, f["Rad"].shape[0] - 1]), t
    satir, sn = [], []
    mjd0 = (np.datetime64(zaman.rstrip("Z")) - np.datetime64("1858-11-17T00:00")) / np.timedelta64(1, "D")
    for yol in sorted((KLASOR / uydu).glob(f"HS_H08_{y}{a}{g}_{s}{d}_*.bz2")):
        b = bz2.BZ2Decompressor().decompress(yol.read_bytes()[:1_300_000], 20000)     # yalnız başlık
        B, i = {}, 0
        for _ in range(struct.unpack_from("<H", b, 3)[0]):
            n, u = struct.unpack_from("<BH", b, i)
            B[n] = i
            i += u
        for k in range(struct.unpack_from("<H", b, B[9] + 3)[0]):
            l, m = struct.unpack_from("<Hd", b, B[9] + 5 + 10 * k)
            satir.append(l - 1.0)
            sn.append((m - mjd0) * 86400)
    o = np.argsort(satir, kind="stable")
    return np.array(satir)[o], np.maximum.accumulate(np.array(sn)[o])


def gunes(zaman):
    """Güneş'in tam altındaki nokta (enlem, boylam; derece), yaklaşık 0,02 derece."""
    n = (np.datetime64(zaman.rstrip("Z")) - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D")
    L, g = np.radians((280.460 + .9856474 * n) % 360), np.radians((357.528 + .9856003 * n) % 360)
    l, e = L + np.radians(1.915 * np.sin(g) + .020 * np.sin(2 * g)), np.radians(23.439 - 4e-7 * n)
    ra, st = np.degrees(np.arctan2(np.cos(e) * np.sin(l), np.cos(l))), (280.46061837 + 360.98564736629 * n) % 360
    return float(np.degrees(np.arcsin(np.sin(e) * np.sin(l)))), float((ra - st + 180) % 360 - 180)
