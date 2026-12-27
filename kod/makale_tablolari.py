"""Makalenin tabloları: tables/Table_1.csv ... Table_4.csv.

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
    from ek_cozumle import alan_tablosu
    o, r = ac.ozet(alan_tablosu()).set_index(["arazi", "alan"]), []
    for al, ad in (("yildiz", "Star camera"), ("dunya_gunes", "Earth and Sun"), ("dunya", "Earth, altitude and rotation (strip)"), ("yukseklik", "Earth, altitude only (band)"),
                   ("kare_10", "Square, 10 km"), ("kare_30", "Square, 30 km"), ("kare_100", "Square, 100 km"), ("kare_300", "Square, 300 km (no fix)")):
        d, y = o.loc[("deniz", al)], o.loc[("yayla", al)]
        km = lambda x: f"{x.yol:.1f} ({x.alt:.1f}-{x.ust:.1f})"
        r.append([ad, f"{d.alan_km2:,.0f}", f"{y.alan_km2:,.0f}", *("-" if np.isnan(x.gok_km) else f"{x.gok_km:.1f}" for x in (d, y)), km(d), km(y)])
    return pd.DataFrame(r, columns=["Search area", "Area, mare (km²)", "Area, highland (km²)", "Error before driving, mare (km)", "Error before driving, highland (km)",
                                    "Drive needed, mare (km)", "Drive needed, highland (km)"])


def uctan():
    from ek_cozumle import uctan_tablosu
    oku = lambda *y: pd.concat([pd.read_csv(f"sonuclar/{q}.csv") for q in y])
    u, c = uctan_tablosu(), oku("cekim_uctan_uca", "cekim_uctan_uca_20km")
    k = pd.read_csv("sonuclar/hata_iki_asama.csv")
    r = []
    for ad, t in (("300 km square only", u[u.yontem == "genis"]), ("Band only", u[u.yontem == "yukseklik"]), ("Strip only", u[u.yontem == "serit"]),
                  ("Band, then square", u[u.yontem == "yuk_iki"]), ("Strip, then square", u[u.yontem == "iki_asama"]),
                  ("  with gravity, not corrected", c[(c.yontem == "iki_asama") & (c.cekim == "duzeltmesiz")]),
                  ("  with gravity, corrected", c[(c.yontem == "iki_asama") & (c.cekim == "duzeltmeli")]), ("  without visual odometry", k[k.yontem == "iki_asama"])):
        h = []
        for uz in (1, 2, 5, 10, 20):
            g = t[t.uzunluk_km == uz]
            assert len(g) in (0, 140 if uz == 20 else 300)
            h.append(f"{(g.hata_m < 500).sum()} ({100 * (g.hata_m < 500).mean():.0f}%)" if len(g) else "-")
        r.append([ad.strip()[0].upper() + ad.strip()[1:] if ad.startswith("  ") else ad, *h])
    return pd.DataFrame(r, columns=["Search", "1 km (of 300)", "2 km (of 300)", "5 km (of 300)", "10 km (of 300)", "20 km (of 140)"])


def md(t):
    return "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(map(str, q)) + " |" for q in t.values])


if __name__ == "__main__":
    T = {1: hatalar(), 2: donukluk(), 3: alan(), 4: uctan()}
    CIKTI.mkdir(exist_ok=True)
    for n, t in T.items():
        t.to_csv(CIKTI / f"Table_{n}.csv", index=False, encoding="utf-8")
        print(f"\nTable {n}\n{md(t)}")
