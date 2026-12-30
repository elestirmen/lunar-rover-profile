"""Makalenin şekilleri: figures klasörüne yazar (180 mm genişlik, 450 dpi).

    python kod/makale_sekilleri.py            hepsi
    python kod/makale_sekilleri.py 1 4        yalnız bunlar
    python kod/makale_sekilleri.py 3 4 7      depodaki sonuç dosyaları yeter; ötekiler ham veri ister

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
MOR, DENIZ_R, YAYLA_R = "#7a4fb5", "#b5477d", INK                     # yöntemlerin renkleri zeminler için kullanılmaz
EN = 180 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "text.color": INK, "axes.edgecolor": "#b0b0b0", "axes.linewidth": .6, "xtick.color": IKINCIL,
                     "ytick.color": IKINCIL, "axes.labelcolor": INK, "axes.titlesize": 8.5, "legend.fontsize": 8, "legend.frameon": False,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.major.width": .6, "ytick.major.width": .6,
                     "mathtext.fontset": "custom", "mathtext.bf": "Arial:bold"})
YER_AD = {"ROSSECRTR": "Rosse", "SWFECUNPIT1": "SW Fecunditatis", "APOLLO16": "Apollo 16", "DOLLANDB": "Dolland B", "FRSHCRATER18": "Fresh crater 18",
          "NECTRIMI": "Nectaris rim I", "NECTRIMII": "Nectaris rim II", "POLYBIUSK01": "Polybius K", "THEOPHILUS": "Theophilus", "THEOPHILUS1": "Theophilus 1",
          "ALDROVANDI2": "Dorsa Aldrovandi", "APOLLO11": "Apollo 11", "APOLLO15_2": "Apollo 15", "ARAGO2_1": "Arago", "CARRELIMP01": "Carrel", "CAUCHY": "Cauchy", "DORSUMNICOL": "Dorsum Nicol",
          "GARDNER01": "Gardner", "ISISOSIRIS": "Isis and Osiris", "JANSENU01": "Jansen U", "LAMONTIMP1": "Lamont", "LINNECRATER": "Linné", "LUNOKHOD2": "Lunokhod 2", "MANILUS": "Manilius",
          "MASKELYNE": "Maskelyne", "MENELAUS": "Menelaus", "MONSESAM": "Mons Esam", "MTMARILYN": "Mount Marilyn", "RILLERDGE": "Serenitatis rille", "SERENRIDGE1": "Serenitatis ridge",
          "SNASCONE01": "Sinas", "SOSIGENES01": "Sosigenes"}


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
    ACIK_M, ACIK_Y = "#86bbff", "#4fd8b4"                              # siyah üstünde: şeridin mavisi, kuşağın yeşili
    import benzetim as b
    from serit_calistir import dunya_tablosu
    dunya = dunya_tablosu("sonuclar/uydu_dunya.csv", "orta", "sonuclar/ilk_deneme.csv")
    rng, d, e, y, o = yolu_kur(yer, tohum, dunya)
    c = s.birim(y["lat"], y["lon"])
    u, v = s.kutupsal(e)
    teta, fi = y["teta"], np.arctan2(c @ v, c @ u)
    e1, e2 = rng.normal(0, s.EGIMOLCER, 2)
    teta_o, fi_o = teta - d["dar_km"] * 1000 / s.RM + e1, fi + d["donme"] + e2 / np.sin(teta)
    z = 2.2414
    yt, yf = z * np.hypot(s.EGIMOLCER, 200 / s.RM), np.hypot(dunya["donme_ust"], z * s.EGIMOLCER / np.sin(teta_o))
    yerler = lambda T, F: (lambda P: (np.degrees(np.arcsin(P[..., 2])), np.degrees(np.arctan2(P[..., 1], P[..., 0]))))(
        np.cos(T)[..., None] * e + np.sin(T)[..., None] * (np.cos(F)[..., None] * u + np.sin(F)[..., None] * v))
    f = plt.figure(figsize=(EN, 4.15), layout="constrained")
    ax = f.subplot_mosaic("AB;CB", width_ratios=[1, 1.42], height_ratios=[1.15, 1])
    # a: kameranın gördüğü
    a = ax["A"]
    durum = b.rastgele_durum(np.random.default_rng(1069))          # ekseni ile aydınlık sınırı arası 24 derece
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
    a.plot([-ku[0] * 215, ku[0] * 262], [-ku[1] * 215, ku[1] * 262], color=ACIK_M, lw=1.3)
    t = np.linspace(np.pi / 2, np.arctan2(ku[1], ku[0]), 40)
    a.plot(235 * np.cos(t), 235 * np.sin(t), color=ACIK_M, lw=1.3)
    a.text(-14, 318, "local vertical", color="white", ha="right", va="center", fontsize=7.5)
    a.text(ku[0] * 275 + 8, ku[1] * 275 + 2, "Earth's axis", color=ACIK_M, va="center", fontsize=7.5)
    a.annotate("", xy=(-300, -330), xytext=(-300, 0), arrowprops=dict(arrowstyle="<|-|>", color=ACIK_Y, lw=1.1, shrinkA=0, shrinkB=0))
    a.plot([-330, 0], [0, 0], color=ACIK_Y, lw=.8, ls=(0, (3, 3)))
    a.text(-285, -268, "altitude: distance\nfrom the sub-Earth point", color=ACIK_Y, fontsize=7.5, va="center")
    a.text(168, 160, "rotation:\nbearing", color=ACIK_M, fontsize=7.5, va="center")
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
        a.plot(kx(blo[q]), ky(bla[q]), color=YESIL, lw=1.4, ls=(0, (5, 2)), zorder=1.5)
    a.fill(np.r_[kx(blo[0]), kx(blo[1])[::-1]], np.r_[ky(bla[0]), ky(bla[1])[::-1]], color=YESIL, alpha=.16, lw=0, zorder=1.2)
    a.set(xlim=(-yk, yk), ylim=(-yk, yk))
    a.annotate("strip: altitude\nand rotation", (kx(klo[0, 47]), ky(kla[0, 47])), xytext=(-34, 8), textcoords="offset points", color=MAVI, fontsize=7.5, ha="center",
               arrowprops=dict(arrowstyle="-", color=MAVI, lw=.7), bbox=dict(fc="white", ec="none", pad=1.5, alpha=.88))
    j = int(np.argmin(np.abs(ky(bla[1]) + 45)))
    a.annotate("band:\naltitude only", (kx(blo[1, j]), ky(bla[1, j])), xytext=(34, 4), textcoords="offset points", color="#00755d", fontsize=7.5, ha="center",
               arrowprops=dict(arrowstyle="-", color="#00755d", lw=.7), bbox=dict(fc="white", ec="none", pad=1.5, alpha=.88))
    k0, d0 = s.dunya_yonu(y["lat"], y["lon"], e)
    son = 80
    yx, yy = kx(np.degrees(y["son"][1][:son + 1])), ky(np.degrees(y["son"][0][:son + 1]))
    a.plot(yx, yy, color="white", lw=3)
    a.plot(yx, yy, color=INK, lw=1.7)
    a.plot(yx[0], yy[0], "o", ms=6, color=INK, mec="white", mew=1.1)
    ys = z * s.EGIMOLCER * np.array([-1, -1, 1, 1, -1])                                     # yıldız kamerası: denemedeki gibi kenarı 6,8 km'lik kare
    sla, slo = yerler(teta + e1 + ys, fi + (e2 + z * s.EGIMOLCER * np.array([-1, 1, 1, -1, -1])) / np.sin(teta))
    sx, sy = kx(slo), ky(sla)
    a.plot(sx, sy, color="white", lw=1.1, ls=(0, (3, 2)))
    a.annotate("star camera", (sx[(sx - sy).argmax()], sy[(sx - sy).argmax()]), xytext=(30, -30), textcoords="offset points", color=INK, fontsize=7.5,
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
    a.plot(o["s"][:son // 2 + 1] / 1000, o["m"][:son // 2 + 1], color=INK, lw=1.1, label="Recorded by the rover")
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
    import ek_denemeler as ek
    from ek_cozumle import alan_tablosu
    o, yonsuz = ac.ozet(alan_tablosu()), ek.yon()
    ad = {"yildiz": ("Star camera", GRI, "o"), "dunya_gunes": ("Earth and Sun", SARI, "s"), "dunya": ("Altitude and rotation", MAVI, "D"),
          "yukseklik": ("Altitude only", YESIL, "v"), "kare_300": ("Heading only (300 km square)", TURUNCU, "^")}
    f, eks = plt.subplots(1, 3, figsize=(EN, 3.05), layout="constrained", width_ratios=[1, 1, 1.05])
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
    for ar, r in (("deniz", DENIZ_R), ("yayla", YAYLA_R)):
        g = o[o.arazi == ar].set_index("alan")
        k, q = g.loc[ac.KARE], g.loc[["yildiz", "dunya_gunes", "dunya", "yukseklik"]]
        x.plot(k.alan_km2, k.yol, color=r, lw=1.6, marker="s", ms=5, mec="white", mew=.9)
        x.errorbar(q.alan_km2, q.yol, yerr=[q.yol - q.alt, q.ust - q.yol], fmt="o", ms=6, color=r, mec="white", mew=.9, elinewidth=1, zorder=4)
        w = np.array([(km ** 2, *yonsuz[ar, km][1]) for km in (10, 30, 100)])
        x.errorbar(w[:, 0], w[:, 1], yerr=[w[:, 1] - w[:, 2], w[:, 3] - w[:, 1]], color=r, lw=1.2, ls=(0, (2, 2)), marker="s", ms=5, mfc="white", mec=r, mew=1.1, elinewidth=1)
    w = o[o.arazi == "yayla"].set_index("alan").alan_km2
    for X, et, ha in ((23, "star camera,\nEarth and Sun", "left"), (w["dunya"], "strip", "center"), (w["yukseklik"], "band", "center")):      # yayla noktalarının altına
        x.text(X, 1.45, et, ha=ha, va="top", fontsize=7, color=IKINCIL, linespacing=1.1)
    x.text(1.1e5, 7.45, "Mare", color=DENIZ_R, ha="right", fontsize=8)
    x.text(1.1e5, 2.3, "Highland", color=YAYLA_R, ha="right", fontsize=8)
    x.plot([], [], color=IKINCIL, lw=1.6, marker="s", ms=5, mec="white", mew=.9, label="square")
    x.plot([], [], color=IKINCIL, lw=1.2, ls=(0, (2, 2)), marker="s", ms=5, mfc="white", mec=IKINCIL, mew=1.1, label="square, heading unknown")
    x.plot([], [], color=IKINCIL, lw=0, marker="o", ms=6, mec="white", mew=.9, label="Earth, Sun or stars")
    x.set_xscale("log")
    x.set_xticks([100, 1e3, 1e4, 1e5], ["10²", "10³", "10⁴", "10⁵"])
    x.minorticks_off()
    x.set(ylim=(0, 14.8), xlim=(20, 1.5e5), yticks=range(0, 13, 2), xlabel="Search area (km²)", ylabel="Drive for 90% correct (km)")
    baslik(x, "c", "Drive needed")
    sade(x)
    x.legend(loc="upper left", handlelength=2, fontsize=7.5, borderaxespad=.1, labelspacing=.25)
    f.legend(*eks[0].get_legend_handles_labels(), loc="outside lower left", ncols=5, columnspacing=1.1, handletextpad=.5)
    kaydet(f, 3)


# ---------------------------------------------------------------- 4
def sekil4():
    import ek_denemeler as ek
    from ek_cozumle import uctan_tablosu
    from nac_cozumle import oranlar
    t = pd.concat([uctan_tablosu(), ek.olasilik_satirlari().replace(dict(yontem=dict(donukluk="olasilik")))], ignore_index=True)
    from nac_sinama import DENIZ
    o = oranlar(t.assign(kaynak="uctan", tur=np.where(t.yer.isin(DENIZ), "deniz", "yayla")))
    f, eks = plt.subplots(1, 2, figsize=(EN, 3.05), sharey=True, layout="constrained")
    ad = {"genis": ("300 km square only", TURUNCU, "^"), "yuk_iki": ("Band (altitude), then square", YESIL, "v"), "iki_asama": ("Strip (altitude and rotation), then square", MAVI, "o"),
          "olasilik": ("Altitude and rotation as probabilities", MOR, "D")}
    for h, x, tur, ba in zip("ab", eks, ("deniz", "yayla"), ("Mare, 24 sites (21 at 20 km)", "Highland, 8 sites (5 at 20 km)")):
        for j, (yo, (et, r, m)) in enumerate(ad.items()):
            g = o[(o.tur == tur) & (o.yontem == yo)].sort_values("uzunluk_km")
            X = np.arange(len(g)) + (j - 1.5) * .12
            x.vlines(X, g.alt, g.ust, color=r, lw=1, alpha=.65)
            x.plot(X[:4], g.dogru[:4], color=r, lw=1.6)
            x.plot(X, g.dogru, color=r, lw=0, marker=m, ms=5.5, mec="white", mew=.9, label=et)
        x.set_xticks(range(5), ["1", "2", "5", "10", "20"])
        x.set(ylim=(-2, 103), xlabel="Drive length (km)")
        baslik(x, h, ba)
        sade(x)
    eks[0].set_ylabel("Correct positions (%)")
    f.legend(*eks[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    kaydet(f, 4)


# ---------------------------------------------------------------- 6
def sekil6():
    from cekim import DOSYA, PPD
    from makale_tablolari import yerler
    a = np.load(DOSYA["kuzey"], mmap_mode="r")[0][:, ::4, ::4]
    x, y = (np.array(q) * s.RM / 1e3 for q in a[:2])
    f, eks = plt.subplots(1, 2, figsize=(EN, 2.95), layout="constrained")
    renk = LinearSegmentedColormap.from_list("mavi", ["#f3f8fe", "#a9cdf6", "#257de0", "#0b3c78"])
    c = pd.concat([pd.read_csv(f"sonuclar/nac_adaylari{q}.csv") for q in ("", "_kuzey")]).set_index("ad")
    kay = {"THEOPHILUS": (1.2, .3), "THEOPHILUS1": (-1.2, -.3), "NECTRIMI": (.7, -.6), "NECTRIMII": (-.4, .6), "DOLLANDB": (.4, -.9), "APOLLO16": (-.3, .5), "ARAGO2_1": (.4, -.2), "SOSIGENES01": (-.3, .3)}
    k, n = 32, x.shape[0] // 2
    for h, ax, d0, ust, ad in zip("ab", eks, (0, n), (30, 0), ("North of the equator", "South of the equator")):
        X, Y = x[d0:d0 + n], y[d0:d0 + n]
        r = ax.imshow(np.hypot(X, Y), extent=(0, 45, ust - 30, ust), cmap=renk, vmin=0, vmax=4, interpolation="bilinear")
        i, j = np.meshgrid(np.arange(k // 2, n, k), np.arange(k // 2, X.shape[1], k), indexing="ij")
        ok = ax.quiver((j + .5) * 4 / PPD, ust - (i + .5) * 4 / PPD, Y[i, j], X[i, j], color=INK, width=.0022, scale=46, alpha=.7)
        for q in yerler().itertuples(index=False):
            p = c.loc[q[2]]
            if (p.enlem > 0) != (ust > 0):
                continue
            dx, dy = kay.get(q[2], (0, 0))
            deniz = q[3] == "mare"
            ax.scatter(p.boylam + dx, p.enlem + dy, s=74, color="white" if deniz else YAYLA_R, ec=DENIZ_R if deniz else YAYLA_R, lw=1, zorder=3)
            ax.text(p.boylam + dx, p.enlem + dy - .05, str(q[0]), ha="center", va="center", fontsize=5.8, color="#8f2f5f" if deniz else "white", zorder=4)
        ax.set(xlabel="East longitude (degrees)", yticks=range(ust - 30, ust + 1, 10), xticks=range(0, 46, 10))
        baslik(ax, h, ad)
    eks[0].set_ylabel("Latitude (degrees)")
    eks[1].quiverkey(ok, .87, 1.06, 2, "2 km", labelpos="E", coordinates="axes", fontproperties=dict(size=7))
    eks[0].scatter([], [], s=50, color="white", ec=DENIZ_R, lw=1, label="mare site")
    eks[0].scatter([], [], s=50, color=YAYLA_R, ec=YAYLA_R, lw=1, label="highland site")
    f.legend(*eks[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, handletextpad=.2)
    cb = f.colorbar(r, ax=eks, shrink=.9, pad=.012, extend="max", ticks=range(5))
    cb.set_label("Position shift (km)")
    cb.outline.set_visible(False)
    kaydet(f, 6)


# ---------------------------------------------------------------- 7
def sekil7():
    import hata_cozumle as hc
    from nac_sinama import DENIZ
    t = hc.topla()["serit"]
    ad = {"yol": ("Distance (2%)", MAVI, "o"), "yon": ("Heading (0.2°)", TURUNCU, "s"), "egim": ("Tilt while driving (0.05°)", YESIL, "D"), "gok": ("Tilt while viewing Earth (0.05°)", SARI, "^")}
    f, eks = plt.subplots(2, 3, figsize=(EN, 4.5), sharex=True, sharey="row", layout="constrained")
    for sat, (tur, ba) in enumerate((("deniz", "Mare"), ("yayla", "Highland"))):
        g = t[t.yer.isin(DENIZ) == (tur == "deniz")]
        for q, uz in enumerate((2, 5, 10)):
            x = eks[sat, q]
            for k, (et, r, m) in ad.items():
                o = 100 * g[(g.hata == k) & (g.uzunluk_km == uz)].groupby("kat").dogru.mean()
                x.plot(o.index, o, color=r, lw=1.6, marker=m, ms=5, mec="white", mew=.9, label=et)
            x.axvline(1, color="#b5b5b5", lw=.8, ls=(0, (4, 3)), zorder=0)
            x.set(ylim=(0, 101), xticks=sorted(t.kat.unique()))
            baslik(x, "abcdef"[3 * sat + q], f"{ba}, {uz} km")
            sade(x)
    for x in eks[1]:
        x.set_xlabel("Error, multiple of the assumed value")
    f.supylabel("Correct positions (%), strip only", fontsize=8)
    f.legend(*eks[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, columnspacing=1.3)
    kaydet(f, 7)


# ---------------------------------------------------------------- 5
def yanlis_ornek(t, dunya, yer="LUNOKHOD2", son=40):
    """Yerin yanlış yolları içinde hatası ortanca olan: ölçülen profil, oturtulmuş hâliyle gerçek ve bulunan yerdeki harita. Şerit araması yinelenir."""
    import nac_sinama as n
    from scipy.optimize import least_squares
    g = t[(t.yer == yer) & ~t.dogru].sort_values("hata_m")
    assert len(g) % 2 and np.isfinite(g.hata_m).all()
    g = g.iloc[len(g) // 2]
    assert g.secilen == "serit"
    s.karo_sec("kuzey" if yer in n.KUZEY else "guney")
    rng, d, e, y, o = yolu_kur(yer, int(g.tohum), dunya)
    c, (u, v) = s.birim(y["lat"], y["lon"]), s.kutupsal(e)
    teta, fi, z = y["teta"], np.arctan2(c @ v, c @ u), 2.2414                              # şerit: serit.deneme ile aynı sıra
    teta_o = teta - d["dar_km"] * 1000 / s.RM + rng.normal(0, s.EGIMOLCER)
    fi_o = fi + d["donme"] + rng.normal(0, s.EGIMOLCER) / np.sin(teta)
    yt, yf, ar = z * np.hypot(s.EGIMOLCER, 200 / s.RM), np.hypot(dunya["donme_ust"], z * s.EGIMOLCER / np.sin(teta_o)), s.ARAMA_ADIMI * s.PIKSEL_M / s.RM
    T, F = np.meshgrid(teta_o + np.arange(-yt, yt + ar, ar), fi_o + np.arange(-yf, yf + ar, ar / np.sin(teta_o)), indexing="ij")
    P = np.cos(T)[..., None] * e + np.sin(T)[..., None] * (np.cos(F)[..., None] * u + np.sin(F)[..., None] * v)
    la, lo = np.arcsin(P[..., 2]), np.arctan2(P[..., 1], P[..., 0])
    H, kose = s.harita_kes((la.min() + la.max()) / 2, (lo.min() + lo.max()) / 2, s.RM * max(np.ptp(la), np.ptp(lo)) / 2 + 12000)
    x = s.kaba_ara(H, kose, la, lo, e, o, {5: son})[0][5]
    a, b, yol, m = (o[q][:son + 1] for q in "absm")
    sk, S2 = yol - yol.mean(), ((yol - yol.mean()) ** 2).sum()

    def oturan(la, lo):
        J, bas, bit = s.ince_oturt(H, kose, la, lo, e, o, son)
        i = int(np.argmin(J))
        B, S = np.array([q[i] for q in bas]), np.array([q[i] for q in bit])
        nokta = lambda q: s.yol_noktasi(*B, *s.dunya_yonu(*B, e), q[0] * (a * np.cos(q[1]) - b * np.sin(q[1])), q[0] * (a * np.sin(q[1]) + b * np.cos(q[1])))
        k, w = least_squares(lambda q: [(nokta(q)[j][-1] - S[j]) * s.RM for j in (0, 1)], [1, 0], x_scale=[.01, .01], xtol=1e-14, ftol=1e-14).x
        f = s.yukseklik(H, kose, *nokta((k, w))) - k * m                                   # kalan: sabit ve eğim oturtmadaki gibi
        egim = (sk @ f) / (S2 + (s.SIGMA / o["egim_s"]) ** 2)
        f = f - f.mean() - egim * sk
        J2 = (f ** 2).sum() / s.SIGMA ** 2 + ((k - 1) / o["oran_s"]) ** 2 + (w / o["yon_s"]) ** 2 + (egim / o["egim_s"]) ** 2
        assert abs(J2 - J[i]) < .02, (J2, J[i])
        return J[i], m + f / k, S
    Jb, hb, S = oturan(x[:, 0], x[:, 1])
    Jg, hg, _ = oturan([y["lat"]], [y["lon"]])
    uzak = float(s.uzaklik(S, [q[son * s.ORNEK] for q in y["son"]]))
    assert np.allclose([Jb, Jg, uzak], [g.maliyet, g.gercek_maliyet, g.hata_m], rtol=1e-3), (Jb, Jg, uzak, g.maliyet, g.gercek_maliyet, g.hata_m)
    s.karo_sec("guney")
    print(f"  {yer} tohum {g.tohum}: hata {uzak / 1000:.1f} km, maliyet {Jb:.1f}, gerçek yerde {Jg:.1f}; kalanın ss'i {np.std(hb - m):.1f} ve {np.std(hg - m):.1f} m, kaydın genişliği {np.ptp(m):.0f} m")
    return yol / 1000, m, hg, hb, uzak


def sekil5(yer="NECTRIMI"):
    import cv2
    import nac_sinama as n
    from serit_calistir import dunya_tablosu
    dunya = dunya_tablosu("sonuclar/uydu_dunya.csv", "orta", "sonuclar/ilk_deneme.csv")
    t = pd.concat([pd.read_csv("sonuclar/uctan_uca.csv")])
    t = t[(t.yontem == "iki_asama") & (t.uzunluk_km == 5)].assign(dogru=lambda q: q.hata_m < 500)
    m = n.model(yer)
    x, e = m.sinir()
    ad = 40 / s.RM
    la, lo = np.arange(e[1], e[0], -ad), np.arange(x[0], x[1], ad / np.cos(e.mean()))
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    N = m(LA, LO)
    H, kose = s.harita_kes(e.mean(), x.mean(), s.RM * max(np.ptp(e), np.ptp(x)) / 2 + 2000)
    F = N - s.yukseklik(H, kose, LA, LO)
    F -= np.nanmedian(F)
    kx, ky = lambda q: (q - x[0]) * np.cos(e.mean()) * s.RM / 1000, lambda q: (q - e[0]) * s.RM / 1000
    f = plt.figure(figsize=(EN, 4.7), layout="constrained")
    eks = f.subplot_mosaic("AB;AC", width_ratios=[1, 1.35], height_ratios=[1.25, 1])
    a = eks["A"]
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
    a = eks["B"]
    import ek_denemeler as ek
    o = ek.yer_ozeti()
    for tur, r, m, et in (("deniz", DENIZ_R, "o", "mare"), ("yayla", YAYLA_R, "s", "highland")):
        g = o[o.tur == tur]
        a.scatter(g.oran, g[5], s=30, color=r, marker=m, ec="white", lw=.8, zorder=3, label=et)
    for y_, (dx, dy, ha) in {"NECTRIMI": (6, -3, "left"), "LUNOKHOD2": (6, -6, "left"), "RILLERDGE": (6, 1, "left"), "CAUCHY": (6, -3, "left")}.items():
        a.annotate(YER_AD[y_], (o.oran[y_], o[5][y_]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7, color=IKINCIL)
    a.set_xscale("log")
    a.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    a.minorticks_off()
    a.set(xlabel="Relief divided by map error", ylabel="Correct positions after 5 km (%)", ylim=(0, 104), xlim=(.8, 20))
    a.legend(loc="lower right", handletextpad=.3)
    baslik(a, "b", "All 32 sites")
    sade(a)
    a = eks["C"]
    km, m, hg, hb, uzak = yanlis_ornek(t, dunya)
    a.plot(km, hg, color=GRI, lw=2.4, label="Map at the true place")
    a.plot(km, hb, color=TURUNCU, lw=1.6, label=f"Map at the place found, {uzak / 1000:.0f} km away")
    a.plot(km, m, color=INK, lw=1.1, label="Recorded by the rover")
    a.set(xlabel="Distance driven (km)", ylabel="Relative elevation (m)", xlim=(0, 5.1))
    a.legend(loc="best", handlelength=1.4, fontsize=7.5)
    baslik(a, "c", "Lunokhod 2, a wrong place")
    sade(a)
    kaydet(f, 5)


if __name__ == "__main__":
    for no in sys.argv[1:] or "1234567":
        globals()[f"sekil{no}"]()
