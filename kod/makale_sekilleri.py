"""Makalenin şekilleri: figures klasörüne yazar (180 mm genişlik, 450 dpi).

    python kod/makale_sekilleri.py            hepsi
    python kod/makale_sekilleri.py 1 4        yalnız bunlar
    python kod/makale_sekilleri.py 3 4 6      depodaki sonuç dosyaları yeter; ötekiler ham veri ister

1 geometri, şerit ve profil   2 gerçek ve yapay Dünya görüntüsü   3 arama alanı ve gereken yol   4 uçtan uca sonuç
5 yerçekimi sapması           6 araç hataları                     7 haritanın bozuk olduğu yer
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LightSource

import serit as s

CIKTI = Path(__file__).parent.parent / "figures"
MAVI, TURUNCU, YESIL, SARI, GRI = "#257de0", "#f47230", "#00a583", "#e09a00", "#8a8a8a"
INK, IKINCIL, IZGARA = "#191919", "#555555", "#e4e4e4"
EN = 180 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "text.color": INK, "axes.edgecolor": "#b0b0b0", "axes.linewidth": .6, "xtick.color": IKINCIL,
                     "ytick.color": IKINCIL, "axes.labelcolor": INK, "axes.titlesize": 8.5, "legend.fontsize": 8, "legend.frameon": False,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.major.width": .6, "ytick.major.width": .6})
YER_AD = {"ROSSECRTR": "Rosse", "SWFECUNPIT1": "SW Fecunditatis", "APOLLO16": "Apollo 16", "DOLLANDB": "Dolland B", "FRSHCRATER18": "Fresh crater 18",
          "NECTRIMI": "Nectaris rim I", "NECTRIMII": "Nectaris rim II", "POLYBIUSK01": "Polybius K", "THEOPHILUS": "Theophilus", "THEOPHILUS1": "Theophilus 1"}


def baslik(ax, harf, metin):
    ax.set_title(rf"$\bf{{({harf})}}$ {metin}", loc="left", color=INK, pad=5)


def sade(ax, eksen="y"):
    ax.grid(axis=eksen, color=IZGARA, lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)


def kaydet(f, no):
    CIKTI.mkdir(parents=True, exist_ok=True)
    f.savefig(CIKTI / f"Figure_{no}.png", dpi=450, facecolor="white")
    plt.close(f)
    print(f"Figure_{no}.png")


def yolu_kur(yer, tohum, dunya, uzunluk=10):
    """Uçtan uca denemenin yolu ve ölçümü (serit.deneme ile aynı rastgele sıra)."""
    import nac_sinama as n
    rng = np.random.default_rng([tohum, 100 + n.YER.index(yer)])
    d = dunya["satir"][rng.integers(len(dunya["satir"]))]
    e = np.array(d["e"])
    y = n.yol_uret(rng, yer, e, uzunluk, "nac")
    o = s.olc(rng, y, 1.0, 0.0)
    return rng, d, e, y, o


# ---------------------------------------------------------------- 1
def sekil1(yer="APOLLO16", tohum=120019):
    import benzetim as b
    from serit_calistir import dunya_tablosu
    dunya = dunya_tablosu("sonuclar/uydu_dunya.csv", "orta", "sonuclar/ilk_deneme.csv")
    rng, d, e, y, o = yolu_kur(yer, tohum, dunya)
    c = s.birim(y["lat"], y["lon"])
    u, v = s.kutupsal(e)
    teta, fi = y["teta"], np.arctan2(c @ v, c @ u)
    teta_o = teta - d["dar_km"] * 1000 / s.RM + rng.normal(0, s.EGIMOLCER)
    fi_o = fi + d["donme"] + rng.normal(0, s.EGIMOLCER) / np.sin(teta)
    z = 2.2414
    yt, yf = z * np.hypot(s.EGIMOLCER, 200 / s.RM), np.hypot(dunya["donme_ust"], z * s.EGIMOLCER / np.sin(teta_o))
    yerler = lambda T, F: (lambda P: (np.degrees(np.arcsin(P[..., 2])), np.degrees(np.arctan2(P[..., 1], P[..., 0]))))(
        np.cos(T)[..., None] * e + np.sin(T)[..., None] * (np.cos(F)[..., None] * u + np.sin(F)[..., None] * v))
    f = plt.figure(figsize=(EN, 4.15), layout="constrained")
    ax = f.subplot_mosaic("AB;CB", width_ratios=[1, 1.42], height_ratios=[1.15, 1])
    # a: kameranın gördüğü
    a = ax["A"]
    durum = b.rastgele_durum(np.random.default_rng(1004))
    b.hazirla()
    rE, rS, RMi, RE = durum["g"]
    ifov, yari, ss = b.kamera_ayari("dar")
    egik = np.radians(-28)
    im = b.dunya_ciz(durum["O"], rE, rS, RE, ifov, yari, ss, egik, (0, 0), b.rastgele_bulut(np.random.default_rng(4)))
    N, R = im.shape[0], 195
    a.imshow(np.clip(im / np.quantile(im[im > 0], .995), 0, 1) ** .6, cmap="gray", extent=(-N / 2, N / 2, -N / 2, N / 2), zorder=1)
    a.set_facecolor("black")
    ku = np.array([np.sin(egik), np.cos(egik)]) if False else np.array([-np.sin(egik), np.cos(egik)])
    a.annotate("", xy=(0, 330), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.3))
    a.plot([-ku[0] * 215, ku[0] * 262], [-ku[1] * 215, ku[1] * 262], color="#ffc24b", lw=1.3)
    t = np.linspace(np.pi / 2, np.arctan2(ku[1], ku[0]), 40)
    a.plot(235 * np.cos(t), 235 * np.sin(t), color="#ffc24b", lw=1.3)
    a.text(-14, 318, "local vertical", color="white", ha="right", va="center", fontsize=7.5)
    a.text(ku[0] * 275 + 8, ku[1] * 275 + 2, "Earth's axis", color="#ffc24b", va="center", fontsize=7.5)
    a.annotate("", xy=(-300, -330), xytext=(-300, 0), arrowprops=dict(arrowstyle="<|-|>", color="white", lw=1.1, shrinkA=0, shrinkB=0))
    a.plot([-330, 0], [0, 0], color="white", lw=.8, ls=(0, (3, 3)))
    a.text(-285, -268, "altitude: distance\nfrom the sub-Earth point", color="white", fontsize=7.5, va="center")
    a.text(168, 160, "rotation:\nbearing", color="#ffc24b", fontsize=7.5, va="center")
    a.fill_between([-430, 430], -390, -330, color="#7d7d7d", zorder=2)
    a.set(xlim=(-400, 430), ylim=(-390, 370), xticks=[], yticks=[])
    baslik(a, "a", "What one image gives")
    # b: harita
    a = ax["B"]
    e0, b0 = np.degrees(y["lat"]), np.degrees(y["lon"])
    T, F = np.meshgrid([-yt, yt], np.linspace(-yf, yf, 60), indexing="ij")
    kla, klo = yerler(teta_o + T, fi_o + F)
    ola, olo = (kla.min() + kla.max()) / 2, (klo.min() + klo.max()) / 2
    yk = 57
    r0, c0 = (int(q) for q in s.piksel(np.radians(ola + yk / 30.32), np.radians(olo - yk / 30.32 / np.cos(np.radians(ola))), (0, 0)))
    r1, c1 = (int(q) for q in s.piksel(np.radians(ola - yk / 30.32), np.radians(olo + yk / 30.32 / np.cos(np.radians(ola))), (0, 0)))
    H = np.memmap(s.KARO, "<f4", "r", shape=(s.SATIR, s.SUTUN))[r0:r1, c0:c1] * 1000.0
    kx, ky = lambda lo: (lo - olo) * 30.32 * np.cos(np.radians(ola)), lambda la: (la - ola) * 30.32
    a.imshow(LightSource(315, 35).hillshade(H, vert_exag=1.6, dx=s.PIKSEL_M, dy=s.PIKSEL_M), cmap="gray", extent=(-yk, yk, -yk, yk), vmin=-.15, vmax=1.15, alpha=.8)
    dis = np.r_[np.arange(60), 60 + np.arange(60)[::-1]]
    X, Y = kx(klo).ravel()[dis], ky(kla).ravel()[dis]
    a.fill(X, Y, color=MAVI, alpha=.32, lw=0)
    a.plot(np.r_[X, X[0]], np.r_[Y, Y[0]], color=MAVI, lw=1.2)
    T, F = np.meshgrid([-yt, yt], np.linspace(-.35, .35, 160), indexing="ij")               # yalnız yükseklik: aynı kuşağın bütün boyu
    bla, blo = yerler(teta_o + T, fi_o + F)
    for q in (0, 1):
        a.plot(kx(blo[q]), ky(bla[q]), color=SARI, lw=1.4, ls=(0, (5, 2)), zorder=1.5)
    a.fill(np.r_[kx(blo[0]), kx(blo[1])[::-1]], np.r_[ky(bla[0]), ky(bla[1])[::-1]], color=SARI, alpha=.16, lw=0, zorder=1.2)
    a.set(xlim=(-yk, yk), ylim=(-yk, yk))
    a.annotate("strip: altitude\nand rotation", (kx(klo[0, 47]), ky(kla[0, 47])), xytext=(-34, 8), textcoords="offset points", color=MAVI, fontsize=7.5, ha="center",
               arrowprops=dict(arrowstyle="-", color=MAVI, lw=.7), bbox=dict(fc="white", ec="none", pad=1.5, alpha=.88))
    j = int(np.argmin(np.abs(ky(bla[1]) + 45)))
    a.annotate("band:\naltitude only", (kx(blo[1, j]), ky(bla[1, j])), xytext=(34, 4), textcoords="offset points", color="#8a5f00", fontsize=7.5, ha="center",
               arrowprops=dict(arrowstyle="-", color="#8a5f00", lw=.7), bbox=dict(fc="white", ec="none", pad=1.5, alpha=.88))
    k0, d0 = s.dunya_yonu(y["lat"], y["lon"], e)
    son = 80
    yx, yy = kx(np.degrees(y["son"][1][:son + 1])), ky(np.degrees(y["son"][0][:son + 1]))
    a.plot(yx, yy, color="white", lw=3)
    a.plot(yx, yy, color=TURUNCU, lw=1.7)
    a.plot(yx[0], yy[0], "o", ms=6, color=TURUNCU, mec="white", mew=1.1)
    aci = np.linspace(0, 2 * np.pi, 80)
    ys = z * s.EGIMOLCER * s.RM / 1000
    a.plot(yx[0] + ys * np.cos(aci), yy[0] + ys * np.sin(aci), color="white", lw=1.1, ls=(0, (3, 2)))
    a.annotate("star camera", (yx[0] + ys * .7, yy[0] - ys * .7), xytext=(30, -30), textcoords="offset points", color=INK, fontsize=7.5,
               arrowprops=dict(arrowstyle="-", color=INK, lw=.7), bbox=dict(fc="white", ec="none", pad=1.5, alpha=.88))
    a.annotate("rover and 5 km drive", (yx[40], yy[40]), xytext=(-36, 40), textcoords="offset points", color=INK, fontsize=7.5, ha="center",
               arrowprops=dict(arrowstyle="-", color=INK, lw=.7), bbox=dict(fc="white", ec="none", pad=1.5, alpha=.88))
    q = np.array([-45, -47])
    a.annotate("", xy=q + 11 * np.array([d0, k0]), xytext=q, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    a.text(-53, -52.5, "to sub-Earth point", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=1.5, alpha=.88))
    a.set(xlabel="East (km)", ylabel="North (km)", xticks=range(-50, 51, 25), yticks=range(-50, 51, 25))
    baslik(a, "b", "What is left to search")
    # c: profil
    a = ax["C"]
    H, kose = s.harita_kes(y["lat"], y["lon"], 9000)
    J, bas, bit = s.ince_oturt(H, kose, [y["lat"]], [y["lon"]], e, o, son // 2)
    h = s.yukseklik(H, kose, *(np.asarray(q)[:son + 1] for q in y["son"]))
    km = np.arange(son + 1) * s.ADIM / 1000
    a.plot(km, h - h[0], color=GRI, lw=2.4, label="Map at the true place")
    a.plot(o["s"][:son // 2 + 1] / 1000, o["m"][:son // 2 + 1], color=TURUNCU, lw=1.4, label="Recorded by the rover")
    a.set(xlabel="Distance driven (km)", ylabel="Relative elevation (m)", xlim=(0, 5.1))
    a.legend(loc="best", handlelength=1.4)
    sade(a)
    baslik(a, "c", "The profile that is matched")
    kaydet(f, 1)
    print("  yer", yer, "tohum", tohum, f"enlem {e0:.2f} boylam {b0:.2f} şerit yarı boyları {yt * s.RM / 1000:.1f} x {yf * np.sin(teta_o) * s.RM / 1000:.1f} km, sonda sapma {s.uzaklik((bit[0][0], bit[1][0]), tuple(q[son] for q in y['son'])):.0f} m")


# ---------------------------------------------------------------- 2
def sekil2(uydu="GOES-16", zaman=None):
    import benzetim as b
    import uydu_cozumle as uc
    import uydu_sinama as us
    b.hazirla()
    t = uc.oku("sonuclar/uydu_sinama.csv")
    if zaman is None:
        g = t[(t.uydu == uydu) & (t.kaynak == "gercek") & (t.kamera == "dar") & t.gorunen_aydinlik.between(.55, .8)]
        zaman = g.iloc[(g.gorunen_aydinlik - .68).abs().argmin()].zaman
    d = us.oku(uydu, zaman)
    O, rE, rS, RE, _ = us.bakis(zaman, float(d["lon0"]), float(d["H"]), (d["sn"].min() + d["sn"].max()) / 2)
    ifov, yari = 2 * np.tan(np.arcsin(b.A / np.linalg.norm(O))) / 390, 245
    G = us.uydu_ciz(d, ifov, yari, 0.0, (0, 0))
    Y = b.dunya_ciz(O, rE, rS, RE, ifov, yari, 2, 0.0, (0, 0), b.rastgele_bulut(np.random.default_rng(12)))
    M = us.taranmis_model(d, zaman, ifov, yari, 2)
    f = plt.figure(figsize=(EN, 4.9), layout="constrained")
    ax = f.subplot_mosaic("ABC;DEF", height_ratios=[1.3, 1])
    f.get_layout_engine().set(h_pad=.05)
    for h, x, im, ad in zip("abc", [ax[q] for q in "ABC"], (G, Y, M), (f"{uydu}, {zaman[:10]}", "Synthetic clouds, same view", "Cloud-free model used for matching")):
        x.imshow(np.clip(im / np.quantile(im[im > .003], .995), 0, 1) ** .6, cmap="gray")
        x.axis("off")
        baslik(x, h, ad)
    g, i = t[t.evre == "olagan"], pd.read_csv("sonuclar/ilk_deneme.csv")
    i = i[i.dunya_aydinligi < .95]
    eks = [ax[q] for q in "DEF"]
    for x in eks[1:]:
        x.sharey(eks[0])
        x.tick_params(labelleft=False)
    for h, x, (k, cap) in zip("def", eks, uc.CAP.items()):
        ciz = lambda q, **kw: x.step(np.r_[.004, np.sort(q)], np.r_[0, np.arange(1, len(q) + 1) / len(q) * 100], where="post", **kw)
        ciz(i[i.kamera == k].donme_hatasi_der.abs(), color=INK, lw=.9, ls=(0, (2, 2)), label="Synthetic clouds, view from the Moon")
        ciz(g[(g.kamera == k) & (g.kaynak == "yapay")].d, color=GRI, lw=1.6, label="Synthetic clouds, view from the satellite")
        ciz(g[(g.kamera == k) & (g.kaynak == "gercek")].d, color=MAVI, lw=1.9, label="Satellite image")
        x.set_xscale("log")
        x.set(xlim=(.01, 180), ylim=(0, 101), xlabel="Rotation error (degrees)")
        x.set_xticks([.01, .1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        x.minorticks_off()
        baslik(x, h, f"Earth {cap} pixels wide")
        sade(x, "both")
    eks[0].set_ylabel("Images with a smaller error (%)")
    f.legend(*eks[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    kaydet(f, 2)
    print("  görüntü", uydu, zaman)


# ---------------------------------------------------------------- 3
def sekil3():
    import alan_cozumle as ac
    from ek_cozumle import alan_tablosu
    o = ac.ozet(alan_tablosu())
    ad = {"yildiz": ("Star camera", GRI, "o"), "dunya_gunes": ("Earth and Sun", SARI, "s"), "dunya": ("Altitude and rotation", MAVI, "D"),
          "yukseklik": ("Altitude only", YESIL, "v"), "kare_300": ("No fix (300 km square)", TURUNCU, "^")}
    f, eks = plt.subplots(1, 3, figsize=(EN, 2.95), layout="constrained", width_ratios=[1, 1, 1.05])
    for h, x, ar, ba in zip("ab", eks, ("deniz", "yayla"), ("Mare", "Highland")):
        for al, (et, r, m) in ad.items():
            q = o[(o.arazi == ar) & (o.alan == al)].iloc[0]
            x.plot(q.L, q.p_ic, color=r, lw=1.6, marker=m, ms=5, mec="white", mew=.9, label=et)
        x.axhline(90, color=IKINCIL, lw=.8, ls=(0, (5, 4)), zorder=1)
        x.set_xscale("log")
        x.set_xticks([.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
        x.minorticks_off()
        x.set(ylim=(-3, 103), xlabel="Drive length (km)")
        baslik(x, h, ba)
        sade(x)
    eks[0].set_ylabel("Correct positions (%)")
    x = eks[2]
    for ar, r in (("deniz", MAVI), ("yayla", "#7a4fb5")):
        g = o[o.arazi == ar].set_index("alan")
        k, q = g.loc[ac.KARE], g.loc[["yildiz", "dunya_gunes", "dunya", "yukseklik"]]
        x.plot(k.alan_km2, k.yol, color=r, lw=1.6, marker="s", ms=5, mec="white", mew=.9)
        x.errorbar(q.alan_km2, q.yol, yerr=[q.yol - q.alt, q.ust - q.yol], fmt="o", ms=6, color=r, mec="white", mew=.9, elinewidth=1, zorder=4)
    for al, et, ust in (("yildiz", "star\ncamera", False), ("dunya_gunes", "Earth\nand Sun", True), ("dunya", "Earth:\nrotation", True), ("yukseklik", "Earth:\naltitude", False)):
        q = o[(o.arazi == "deniz") & (o.alan == al)].iloc[0]
        x.annotate(et, (q.alan_km2, q.ust if ust else q.alt), xytext=(0, 3 if ust else -3), textcoords="offset points", ha="center",
                   va="bottom" if ust else "top", fontsize=7, color=IKINCIL)
    x.text(3.2e4, 7.05, "Mare", color=MAVI, ha="center", fontsize=8)
    x.text(2.6e4, 2.2, "Highland", color="#7a4fb5", ha="center", fontsize=8)
    x.plot([], [], color=GRI, lw=1.6, marker="s", ms=5, mec="white", mew=.9, label="square area")
    x.plot([], [], color=GRI, lw=0, marker="o", ms=6, mec="white", mew=.9, label="celestial fix")
    x.set_xscale("log")
    x.set_xticks([100, 1e3, 1e4, 1e5], ["10²", "10³", "10⁴", "10⁵"])
    x.minorticks_off()
    x.set(ylim=(0, 8), xlim=(20, 1.5e5), xlabel="Search area (km²)", ylabel="Drive for 90% correct (km)")
    baslik(x, "c", "Drive needed")
    sade(x)
    x.legend(loc="lower right", handlelength=1.5, ncols=2, columnspacing=1.2)
    f.legend(*eks[0].get_legend_handles_labels(), loc="outside lower left", ncols=5, columnspacing=1.1, handletextpad=.5)
    kaydet(f, 3)


# ---------------------------------------------------------------- 4
def sekil4():
    from ek_cozumle import uctan_tablosu
    from nac_cozumle import oranlar
    t = uctan_tablosu()
    from nac_sinama import DENIZ
    o = oranlar(t.assign(kaynak="uctan", tur=np.where(t.yer.isin(DENIZ), "deniz", "yayla")))
    f, eks = plt.subplots(1, 2, figsize=(EN, 2.85), sharey=True, layout="constrained")
    ad = {"genis": ("300 km square only", TURUNCU, "^"), "yuk_iki": ("Band (altitude), then square", YESIL, "v"), "iki_asama": ("Strip (altitude and rotation), then square", MAVI, "o")}
    for h, x, tur, ba in zip("ab", eks, ("deniz", "yayla"), ("Mare, 2 sites", "Highland, 8 sites (5 at 20 km)")):
        for j, (yo, (et, r, m)) in enumerate(ad.items()):
            g = o[(o.tur == tur) & (o.yontem == yo)].sort_values("uzunluk_km")
            X = np.arange(len(g)) + (j - 1) * .13
            x.vlines(X, g.alt, g.ust, color=r, lw=1, alpha=.65)
            x.plot(X[:4], g.dogru[:4], color=r, lw=1.6)
            x.plot(X, g.dogru, color=r, lw=0, marker=m, ms=5.5, mec="white", mew=.9, label=et)
        x.set_xticks(range(5), ["1", "2", "5", "10", "20"])
        x.set(ylim=(-2, 103), xlabel="Drive length (km)")
        baslik(x, h, ba)
        sade(x)
    eks[0].set_ylabel("Correct positions (%)")
    f.legend(*eks[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    kaydet(f, 4)


# ---------------------------------------------------------------- 5
def sekil5():
    from cekim import KLASOR, PPD
    a = np.load(KLASOR / "karo_sapma.npy", mmap_mode="r")[0]
    x, y = (np.array(q[::4, ::4]) * s.RM / 1e3 for q in a[:2])
    f, ax = plt.subplots(figsize=(EN, 4.1), layout="constrained")
    renk = LinearSegmentedColormap.from_list("mavi", ["#f3f8fe", "#a9cdf6", "#257de0", "#0b3c78"])
    r = ax.imshow(np.hypot(x, y), extent=(0, 45, -30, 0), cmap=renk, vmin=0, vmax=4, interpolation="bilinear")
    k = 32
    i, j = np.meshgrid(np.arange(k // 2, x.shape[0], k), np.arange(k // 2, x.shape[1], k), indexing="ij")
    ax.quiver((j + .5) * 4 / PPD, -(i + .5) * 4 / PPD, y[i, j], x[i, j], color=INK, width=.0013, scale=62, alpha=.75)
    c = pd.read_csv("sonuclar/uctan_uca.csv").groupby("yer")[["enlem", "boylam"]].median()
    ax.scatter(c.boylam, c.enlem, s=26, color="white", ec=INK, lw=1.2, zorder=3)
    kay = {"THEOPHILUS1": (-2, 8, "right"), "SWFECUNPIT1": (0, 7, "center"), "NECTRIMII": (0, 7, "center"), "THEOPHILUS": (6, -8, "left"), "DOLLANDB": (6, -8, "left"), "APOLLO16": (6, 4, "left")}
    for ad, q in c.iterrows():
        dx, dy, ha = kay.get(ad, (6, 4, "left"))
        ax.annotate(YER_AD[ad].replace("Nectaris rim II", "Nectaris\nrim II").replace("SW Fec", "SW\nFec"), (q.boylam, q.enlem), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7, bbox=dict(fc="white", ec="none", pad=.8, alpha=.75))
    ax.set(xlabel="East longitude (degrees)", ylabel="Latitude (degrees)", yticks=range(-30, 1, 10), xticks=range(0, 46, 5))
    cb = f.colorbar(r, ax=ax, shrink=.85, pad=.015, extend="max", ticks=range(5))
    cb.set_label("Position shift (km)")
    cb.outline.set_visible(False)
    kaydet(f, 5)


# ---------------------------------------------------------------- 6
def sekil6():
    import hata_cozumle as hc
    t = hc.topla()["serit"]
    ad = {"yol": ("Distance (2%)", MAVI, "o"), "yon": ("Heading (0.2°)", TURUNCU, "s"), "egim": ("Tilt while driving (0.05°)", YESIL, "D"), "gok": ("Tilt while viewing Earth (0.05°)", SARI, "^")}
    f, eks = plt.subplots(1, 3, figsize=(EN, 2.75), sharey=True, layout="constrained")
    for h, x, uz in zip("abc", eks, (2, 5, 10)):
        for k, (et, r, m) in ad.items():
            o = 100 * t[(t.hata == k) & (t.uzunluk_km == uz)].groupby("kat").dogru.mean()
            x.plot(o.index, o, color=r, lw=1.6, marker=m, ms=5, mec="white", mew=.9, label=et)
        x.axvline(1, color="#b5b5b5", lw=.8, ls=(0, (4, 3)), zorder=0)
        x.set(xlabel="Error, multiple of the assumed value", ylim=(48, 101), xticks=sorted(t.kat.unique()))
        baslik(x, h, f"{uz} km drives")
        sade(x)
    eks[0].set_ylabel("Correct positions (%), strip only")
    f.legend(*eks[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, columnspacing=1.3)
    kaydet(f, 6)


# ---------------------------------------------------------------- 7
def sekil7(yer="NECTRIMI"):
    import cv2
    import nac_sinama as n
    from serit_calistir import dunya_tablosu
    dunya = dunya_tablosu("sonuclar/uydu_dunya.csv", "orta", "sonuclar/ilk_deneme.csv")
    t = pd.concat([pd.read_csv("sonuclar/uctan_uca.csv")])
    t = t[(t.yontem == "iki_asama") & (t.uzunluk_km == 5)].assign(dogru=lambda q: q.hata_m < 500)
    m = n.model(yer)
    x = (m.x0 + np.array([0, m.sutun]) * m.px[0]) / (s.RM * np.cos(m.enlem_ts * s.D2R)) + np.pi
    e = (m.y0 - np.array([m.satir, 0]) * m.px[1]) / s.RM
    ad = 40 / s.RM
    la, lo = np.arange(e[1], e[0], -ad), np.arange(x[0], x[1], ad / np.cos(e.mean()))
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    N = m(LA, LO)
    H, kose = s.harita_kes(e.mean(), x.mean(), s.RM * max(np.ptp(e), np.ptp(x)) / 2 + 2000)
    F = N - s.yukseklik(H, kose, LA, LO)
    F -= np.nanmedian(F)
    kx, ky = lambda q: (q - x[0]) * np.cos(e.mean()) * s.RM / 1000, lambda q: (q - e[0]) * s.RM / 1000
    f, eks = plt.subplots(1, 2, figsize=(EN, 4.2), layout="constrained", width_ratios=[1, 1.35])
    a = eks[0]
    a.set_facecolor("#f0f0f0")
    r = a.imshow(F, extent=(0, kx(x[1]), 0, ky(e[1])), cmap="RdBu_r", vmin=-50, vmax=50, aspect="equal", interpolation="nearest")
    yan = {}
    for tohum in sorted(t[t.yer == yer].tohum):
        _, _, _, y, _ = yolu_kur(yer, tohum, dunya)
        ok = bool(t[(t.yer == yer) & (t.tohum == tohum)].dogru.iloc[0])
        q = kx(y["son"][1][:81]), ky(y["son"][0][:81])
        a.plot(*q, color="white", lw=2, zorder=3 + (not ok))
        yan[ok], = a.plot(*q, color=INK if ok else TURUNCU, lw=1.1, zorder=3.5 + (not ok))
    a.set(xlabel="East (km)", ylabel="North (km)", ylim=(0, 53.5))
    baslik(a, "a", YER_AD[yer] + ", 5 km drives")
    a.legend([yan[True], yan[False]], ["found", "wrong"], loc="upper center", ncols=2, handlelength=1.1, columnspacing=1)
    cb = f.colorbar(r, ax=a, orientation="horizontal", shrink=.9, pad=.02, extend="both", ticks=(-50, -25, 0, 25, 50))
    cb.set_label("NAC model minus SLDEM2015 (m)")
    cb.outline.set_visible(False)
    a = eks[1]
    f5 = pd.read_csv("sonuclar/yukseklik_uctan.csv").drop_duplicates(["yer", "tohum"])[["yer", "tohum", "harita_farki5_std_m"]]
    t = t.merge(f5, on=["yer", "tohum"])
    sira = t.groupby("yer").harita_farki5_std_m.median().sort_values().index
    rng = np.random.default_rng(2)
    for i, yr in enumerate(sira):
        g = t[t.yer == yr]
        dy = rng.uniform(-.22, .22, len(g))
        ok = g.dogru.values
        a.scatter(g.harita_farki5_std_m[ok], i + dy[ok], s=13, color="#a9cdf6", ec=MAVI, lw=.5, label="found" if not i else None)
        a.scatter(g.harita_farki5_std_m[~ok], i + dy[~ok], s=24, color=TURUNCU, ec="white", lw=.6, zorder=3, label=None)
    a.scatter([], [], s=24, color=TURUNCU, label="wrong")
    a.set_yticks(range(len(sira)), [YER_AD[q] for q in sira])
    a.set(xlabel="NAC model minus SLDEM2015 along the drive, standard deviation (m)", xlim=(0, None))
    a.legend(loc="lower right", handletextpad=.3)
    baslik(a, "b", "All sites, 5 km drives")
    sade(a, "x")
    kaydet(f, 7)


if __name__ == "__main__":
    for no in sys.argv[1:] or "1234567":
        globals()[f"sekil{no}"]()
