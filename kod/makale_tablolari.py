"""Makalenin tabloları: tables/Table_1.csv ... Table_5.csv (5: ekteki yer tablosu).

    python kod/makale_tablolari.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import serit as s

CIKTI = Path(__file__).parent.parent / "tables"


def hatalar():
    d = lambda x: f"{np.degrees(x):g}°"
    y = lambda x: f"{100 * x:g}%"
    return pd.DataFrame([
        ["Distance", y(s.ORAN_SABIT), y(s.ORAN_ADIM), "1-4% with image matching, up to 15% with wheels and inertial unit (Wan et al., 2014); 2% (Maimone et al., 2007)"],
        ["Heading relative to Earth", d(s.YON_SABIT), d(s.YON_ADIM), "0.11° from the Sun, at rest (Yang et al., 2014); 0.5° allowed on Mars rovers (Ali et al., 2005)"],
        ["Tilt while driving", d(s.EGIM_SABIT), d(s.EGIM_ADIM), "none found"],
        ["Tilt while viewing Earth, per axis", d(s.EGIMOLCER), "-", "0.02°, at rest (Yang et al., 2014)"],
    ], columns=["Quantity", "Constant over the drive", "Random, per 62.5 m", "Published values"])


def donukluk():
    import uydu_cozumle as uc
    t, r = uc.oku("sonuclar/uydu_sinama.csv"), []
    for k, c in uc.CAP.items():
        for q, ad in (("gercek", "Satellite"), ("yapay", "Synthetic")):
            x, f = (t[(t.kamera == k) & (t.kaynak == q) & (t.evre == e)] for e in ("olagan", "dolun"))
            h = [f"{g(x.d):.2f} ({a[0]:.2f}-{a[1]:.2f})" for g in uc.OLCU.values() for a in [uc.aralik(x, g)]]
            h[2] = h[2].replace("116.76", "117")
            r.append([f"{c} pixels", ad, *h, f"{100 * (x.d > 10).mean():.0f}%", f"{f.d.median():.2f}", f"{100 * (f.d > 10).mean():.0f}%"])
    return pd.DataFrame(r, columns=["Disk", "Clouds", "Median (°)", "90th percentile (°)", "97.5th percentile (°)", "Above 10°", "Nearly full Earth: median (°)", "Nearly full Earth: above 10°"])


def alan():
    import alan_cozumle as ac
    import ek_denemeler as ek
    from ek_cozumle import alan_tablosu
    o, r = ac.ozet(alan_tablosu()).set_index(["arazi", "alan"]), []
    for al, ad in (("yildiz", "Star camera"), ("dunya_gunes", "Earth and Sun"), ("dunya", "Earth, altitude and rotation (strip)"), ("yukseklik", "Earth, altitude only (band)"),
                   ("kare_10", "Square, 10 km"), ("kare_30", "Square, 30 km"), ("kare_100", "Square, 100 km"), ("kare_300", "Square, 300 km (heading only)")):
        d, y = o.loc[("deniz", al)], o.loc[("yayla", al)]
        km = lambda x: f"{x.yol:.1f} ({x.alt:.1f}-{x.ust:.1f})"
        r.append([ad, f"{d.alan_km2:,.0f}", f"{y.alan_km2:,.0f}", *("-" if np.isnan(x.gok_km) else f"{x.gok_km:.1f}" for x in (d, y)), km(d), km(y)])
    yonsuz = ek.yon()
    for k in (10, 30, 100):
        r.append([f"Square, {k} km, heading unknown", *2 * (f"{k * k:,}",), "-", "-", *("{:.1f} ({:.1f}-{:.1f})".format(*yonsuz[ar, k][1]) for ar in ("deniz", "yayla"))])
    return pd.DataFrame(r, columns=["Search area", "Area, mare (km²)", "Area, highland (km²)", "Error before driving, mare (km)", "Error before driving, highland (km)",
                                    "Drive needed, mare (km)", "Drive needed, highland (km)"])


ARAMA = {"genis": "300 km square only", "kusak": "Band only", "serit": "Strip only", "kusak_kare": "Band, then square", "serit_kare": "Strip, then square",
         "yukseklik": "Altitude as probability", "donukluk": "Altitude and rotation as probabilities", "cekim_duzeltmesiz": "Strip, then square, with gravity, not corrected",
         "cekim_duzeltmeli": "Strip, then square, with gravity, corrected", "tekerlek": "Strip, then square, without visual odometry"}


def uctan():
    """Uçtan uca deneme: doğru bulunan yolların yüzdesi, deniz / yayla (20 km ayrı yollardan)."""
    import ek_denemeler as ek
    p, r = ek.genis_tablo(), []

    def oran(m, tur, uz):
        v = p.loc[(p.tur == tur) & (p.uzunluk_km == uz), m]
        assert v.notna().all() or v.isna().all(), (m, tur, uz)
        o = 100 * v.mean()
        return None if v.isna().all() else f"{o:.{int(99.5 <= o < 100)}f}"
    for m, ad in ARAMA.items():
        h = [[oran(m, tur, uz) for tur in ("deniz", "yayla")] for uz in (1, 2, 5, 10, 20)]
        r.append([ad, *("-" if None in x else " / ".join(x) for x in h)])
    return pd.DataFrame(r, columns=["Search"] + [f"{uz} km" for uz in (1, 2, 5, 10, 20)])


def yerler():
    """Sınama yerleri: numara (şekil 6'daki), ad, NAC modeli, konum, pürüz, harita farkı ve doğru bulunan yol sayısı."""
    from ek_cozumle import uctan_tablosu
    from makale_sekilleri import YER_AD
    from nac_sinama import DENIZ, YER
    a = pd.concat([pd.read_csv(f"sonuclar/nac_adaylari{q}.csv") for q in ("", "_kuzey")]).set_index("ad").loc[list(YER)]
    f = pd.read_csv("sonuclar/yukseklik_uctan.csv").drop_duplicates(["yer", "tohum"]).groupby("yer").harita_farki5_std_m.median()
    u = uctan_tablosu()
    d = u[(u.yontem == "iki_asama")].pivot_table(index="yer", columns="uzunluk_km", values="dogru", aggfunc="sum")
    a["deniz"] = [q in DENIZ for q in a.index]
    a["isim"] = [YER_AD[q] for q in a.index]
    a = a.sort_values(["deniz", "isim"], ascending=[False, True])
    yon = lambda v, p, n: f"{abs(v):.1f}° {p if v >= 0 else n}"
    r = [[k, q.isim, y, "mare" if q.deniz else "highland", yon(q.enlem, "N", "S"), yon(q.boylam, "E", "W"), f"{q.engebe_m:.0f}", f"{f[y]:.1f}", int(d.loc[y, 2]), int(d.loc[y, 5]), int(d.loc[y, 10])]
         for k, (y, q) in enumerate(a.iterrows(), 1)]
    return pd.DataFrame(r, columns=["No.", "Site", "NAC model", "Terrain", "Latitude", "Longitude", "Relief (m)", "Map difference (m)", "2 km", "5 km", "10 km"])


def md(t):
    return "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(map(str, q)) + " |" for q in t.values])


if __name__ == "__main__":
    T = {1: hatalar(), 2: donukluk(), 3: alan(), 4: uctan(), 5: yerler()}
    CIKTI.mkdir(exist_ok=True)
    for n, t in T.items():
        t.to_csv(CIKTI / f"Table_{n}.csv", index=False, encoding="utf-8")
        print(f"\nTable {n}\n{md(t)}")
