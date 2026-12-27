"""Makalenin metnindeki sayılar: her biri sonuç dosyalarından yeniden hesaplanır ve geçtiği cümle parçasıyla tables/numbers.csv'ye yazılır.

    python kod/sayilar.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import alan_cozumle as ac
import hata_cozumle as hc
import serit as s
import uydu_cozumle as uc
from cozumle import oku as ilk_oku, toplam_hata
from scipy.stats import beta

import ek_cozumle as hk
from nac_cozumle import aralik
from serit_calistir import dunya_tablosu

L = []


def bak(kaynak, *parcalar):
    for p in parcalar:
        L.append(dict(source=kaynak, sentence=p))


def eksi(x, n=1):
    return f"{x:.{n}f}".replace("-", "−")


# ---- yöntem sabitleri
import benzetim
benzetim.hazirla()
_t = benzetim._S["ts"].tdb_jd(benzetim._S["jd0"] + np.arange(0, 6 * 365.25, .125))
PAR = np.arcsin(1737.4 / (benzetim._S["E"] - benzetim._S["M"]).at(_t).distance().km.min())           # 2027-2032'nin en yakın Dünya'sı
bak("serit.py", f"a tilt error of 0.05° corresponds to {np.radians(.05) * s.RM / 1e3:.1f} km", f"by {np.radians(1) * np.sin(np.radians(45)) * s.RM / 1e3:.0f} km at θ = 45°", f"at most {np.degrees(PAR):.2f}° or {PAR * 1737.4:.1f} km on the ground",
    f"For every {s.ADIM} m", f"every {s.ADIM * s.ORNEK:.0f} m", f"candidate starting point, {s.ARAMA_ADIMI * s.PIKSEL_M:.0f} m apart", f"The {s.ADAY} best local minima", f"σ = {s.SIGMA} m",
    f"The strip was sized to contain the rover in about {100 * s.KAPSAMA ** 2:.0f}% of cases", f"so it should contain the rover in {100 * s.KAPSAMA:.1f}%", f"p = {s.KAPSAMA ** 2:.2f} the probability that the strip", "1.02, 1.04, 1.09, 1.24 and 1.66" if list(s.UYUM_SINIRI.values()) == [1.02, 1.04, 1.09, 1.24, 1.66] else "??", f"Gaussian of {s.HARITA_YUMUSATMA:.0f} m", f"512 pixels per degree or {s.PIKSEL_M:.0f} m")
D = dunya_tablosu("sonuclar/ilk_deneme.csv", "orta")
yt = 2.2414 * np.hypot(s.EGIMOLCER, 200 / s.RM)
bak("ilk_deneme.csv", f"The half-width towards Earth is {yt * s.RM / 1e3:.1f} km", f"the simulated rotation errors, {np.degrees(D['donme_ust']):.1f}°", f"a band about {2 * yt * s.RM / 1e3:.0f} km wide")
halka = 2 * np.pi * s.RM * np.sin(np.radians(35)) * 2 * yt * s.RM / 1e6
h = pd.read_csv("sonuclar/harita_hatasi.csv")
bak("harita_hatasi.csv", f"at {len(h)} places", f"a median of {h.fark_40.median():.1f} m, and its correlation fell to one half over {h.boy_40.median():.0f} m")
f0 = 2 * np.degrees(np.arccos(2 * .95 - 1)) / 360 * 29.53
bak("geometri", "nine times closer" if round(384400 / 42164) == 9 else "??", f"would show it about {round(1.9 / 16 * 1024, -1):.0f} pixels wide")

# ---- 1. soru: görüntü
d, rng = ilk_oku("sonuclar/ilk_deneme.csv"), np.random.default_rng(5)
g, q = d[d.dunya_aydinligi < .95], {}
for k, x in g.groupby("kamera"):                                     # cozumle.py ile aynı sıra ve tohum
    q[k] = (len(x), *toplam_hata(x, .05, rng))
n, e, r, t = q["orta"]
Q = lambda x, p: np.quantile(np.abs(x), p)
bak("ilk_deneme.csv", f"In the {n} simulated cases", f"a median position error of {Q(e, .5):.1f} km", f"Towards Earth 95% of the errors lay within {Q(r, .95):.1f} km", f"across, 95% lay within {Q(t, .95):.1f} km",
    f"With 390 pixels the median fell to {Q(q['dar'][1], .5):.1f} km", f"With 30 pixels it rose to {Q(q['genis'][1], .5):.1f} km",
    f"and {100 * (g[g.kamera == 'genis'].donme_hatasi_der.abs() > 10).mean():.0f}% of the images were matched")
x = d[(d.kamera == "orta") & (d.dunya_aydinligi >= .95)]
x = np.hypot(x.merkez_x_hatasi_ys, x.merkez_y_hatasi_ys) / 3600
bak("ilk_deneme.csv", f"in the {len(x)} simulated cases with more than 95% of the disk lit its error stayed below {np.ceil(x.max() * 100) / 100:.2f}°")
x = d[(d.dunya_aydinligi < .95) & (d.gunes_yuksekligi > 5) & d.gunes_dunya_acisi.between(15, 165)]
for k, y in x.groupby("kamera"):
    a, b = Q(toplam_hata(y, .05, rng)[0], .5), Q(toplam_hata(y, .05, rng, gunes=True)[0], .5)
    if k == "orta":
        bak("ilk_deneme.csv", f"fell from {a:.1f} to {b:.1f} km in the {len(y)} cases with the Sun at least 5° above the horizon")
u = uc.oku("sonuclar/uydu_saglama.csv")
bak("uydu_saglama.csv", f"was only {u[(u.kaynak == 'bulutsuz') & (u.kamera == 'orta') & (u.evre == 'olagan')].d.median():.2f}° at 90 pixels")
t = uc.oku("sonuclar/uydu_sinama.csv")
sec = lambda ev, ka, kam="orta": t[(t.evre == ev) & (t.kaynak == ka) & (t.kamera == kam)]
G, Y, F = sec("olagan", "gercek"), sec("olagan", "yapay"), sec("dolun", "gercek")
rng = np.random.default_rng(3)
for k in uc.CAP:
    a, b = ([v.d.to_numpy() for _, v in sec("olagan", z, k).groupby("zaman")] for z in ("gercek", "yapay"))
    f = lambda i: np.median(np.concatenate([a[j] for j in i])) / np.median(np.concatenate([b[j] for j in i]))
    z = np.quantile([f(rng.integers(len(a), size=len(a))) for _ in range(2000)], (.025, .975))
    if k == "orta":
        bak("uydu_sinama.csv", f"a ratio of {f(range(len(a))):.2f} ({z[0]:.2f}-{z[1]:.2f})")
A = uc.aralik(G, uc.OLCU["%97,5"])
bak("uydu_sinama.csv", f"On {len(G)} satellite images the median rotation error was {G.d.median():.2f}°, against {Y.d.median():.2f}°",
    f"the rotation error was {G.d.median():.2f}° on satellite images and {Y.d.median():.2f}° with synthetic clouds", f"displaced from the Sun by {-G.merkez_gunes_px.median():.1f} pixels", f"about {-G.merkez_gunes_px.median() * G.km_px.iloc[0]:.1f} km on the Moon",
    f"median error at 90 pixels rises to {F.d.median():.1f}°", f"None of the {len(F)} satellite images" if (F.d > 10).sum() == 0 else "??", f"against {100 * (sec('dolun', 'yapay').d > 10).mean():.0f}% of the synthetic ones",
    f"One such case in {len(G)} images is compatible with a true rate anywhere between {100 * beta.ppf(.025, 1, len(G)):.2f}% and {100 * beta.ppf(.975, 2, len(G) - 1):.0f}%" if (G.d > 10).sum() == 1 else "??", f"{t.zaman.nunique()} for the test" if False else f"the other {t[t.kaynak == 'gercek'].groupby('kamera').size().iloc[0]} for the test")
c1, c2 = sec("ince", "gercek"), sec("ince", "yapay")
bak("uydu_sinama.csv", f"the {dict([(9, 'nine')])[len(c1)]} test images with less than 3% of the disk lit gave a median error of {c1.d.median():.1f}°, against {c2.d.median():.1f}° with synthetic clouds")
v = uc.oku("sonuclar/uydu_gelistirme.csv")
v = v[(v.kaynak == "gercek") & (v.kamera == "orta") & (v.evre == "dolun")]
bak("uydu_gelistirme.csv", "but one of three such images in the development set was" if (len(v), (v.d > 10).sum()) == (3, 1) else "??")
v = pd.read_csv("sonuclar/uydu_tek_hata.csv")
bak("uydu_tek_hata.csv", f"One thin crescent, {100 * v.gorunen_aydinlik[0]:.0f}% lit, gave an error of {abs(v.donme_hatasi_der[0]):.1f}°, whereas {len(v) - 1} repetitions", f"stayed within {v.donme_hatasi_der[1:].abs().max():.1f}°")

# ---- 2. soru: alan
o = ac.ozet(hk.alan_tablosu())
E, S = hk.egim(), {}
for ar in ("deniz", "yayla"):
    w = o[o.arazi == ar].set_index("alan")
    k = w.loc[ac.KARE]
    m, b = np.polyfit(np.log10(k.alan_km2.astype(float)), k.yol.astype(float), 1)
    S[ar] = max(abs(w.yol[a] - (b + m * np.log10(w.alan_km2[a]))) for a in ("yildiz", "dunya_gunes", "dunya", "yukseklik"))
A2 = o.set_index(["arazi", "alan"]).alan_km2
e3 = "{:.2f} km ({:.2f}-{:.2f})"
bak("alan.csv", f"by {e3.format(*E['deniz'])} in mare and by {e3.format(*E['yayla'])} in highland terrain", f"grew by {E['yayla'][0]:.1f}-{E['deniz'][0]:.1f} km for each tenfold increase", f"grows by {E['yayla'][0]:.1f}-{E['deniz'][0]:.1f} km for each tenfold increase",
    f"within {S['deniz']:.1f} km in mare and {S['yayla']:.1f} km in the highlands", f"removed {100 * (1 - A2['deniz', 'yukseklik'] / 9e4):.0f}% of the square", f"about {round(halka, -3):,.0f} km^2^ at θ = 35°",
    f"would then save about {(E['deniz'][0] * np.log10(halka / A2['deniz', 'dunya']) + E['yayla'][0] * np.log10(halka / A2['yayla', 'dunya'])) / 2:.1f} km",
    "another factor of three to five" if (round(A2['deniz', 'yukseklik'] / A2['deniz', 'dunya']), round(A2['yayla', 'yukseklik'] / A2['yayla', 'dunya'])) == (3, 5) else "??")
K, _ = hk.alan_farklari()
ar_ = lambda x: f"{x[0]:.1f} km (" + (f"{eksi(x[1])} to {x[2]:.1f}" if x[1] < 0 else f"{x[1]:.1f}-{x[2]:.1f}") + ")"
k3 = lambda a, b: (K["deniz", a, b], K["yayla", a, b])
d1, y1 = k3("kare_300", "yukseklik")
d2, y2 = k3("yukseklik", "dunya")
d3, y3 = k3("dunya", "yildiz")
bak("alan.csv + yukseklik_alan.csv", f"shortened the drive by {ar_(d1)} in mare and by {ar_(y1)} in the highlands", f"added {ar_(d2)} and {ar_(y2)}", f"a further {ar_(d3)} and {ar_(y3)}",
    f"The altitude of Earth shortened it by {d1[0]:.1f}-{y1[0]:.1f} km" if False else f"the altitude of Earth shortened it by {d1[0]:.1f}-{y1[0]:.1f} km", f"The rotation added only {d2[0]:.1f}-{y2[0]:.1f} km and a star camera a further {y3[0]:.1f}-{d3[0]:.1f} km",
    f"shortens it by {d1[0]:.1f}-{y1[0]:.1f} km", f"adds only {d2[0]:.1f}-{y2[0]:.1f} km",
    "In both terrains the altitude alone brought more than half" if all(K[ar, 'kare_300', 'yukseklik'][0] > .5 * K[ar, 'kare_300', 'yildiz'][0] for ar in S) else "??",
    f"in at most {o.kacan.max():.1f}% of the cases")

# ---- 3. soru: uçtan uca
oku = lambda *y: pd.concat([pd.read_csv(f"sonuclar/{q}.csv") for q in y], ignore_index=True).assign(dogru=lambda x: x.hata_m < 500)
t = hk.uctan_tablosu()
p = t.pivot(index=["yer", "tohum", "uzunluk_km"], columns="yontem", values="dogru").astype(float).reset_index()
y = lambda m, uz: 100 * p[p.uzunluk_km == uz][m].mean()
def fark(a, b, uz):
    g = p[p.uzunluk_km == uz]
    g = g.assign(f=100 * (g[a] - g[b]))
    return (g.f.mean(), *hk.capraz_aralik(g, "f"))
i = t[t.yontem == "iki_asama"]
hm = i[i.dogru].groupby("uzunluk_km").hata_m.median()
su = t.groupby(["yontem", "uzunluk_km"]).sure_s.mean()
B1, R1 = fark("yuk_iki", "genis", 2), fark("iki_asama", "yuk_iki", 2)
u3 = lambda uz: (y("genis", uz), y("yuk_iki", uz), y("iki_asama", uz))
loo = [100 * (g.iki_asama - g.genis).mean() for g in (p[(p.uzunluk_km == 2) & (p.yer != q)] for q in p.yer.unique())]
bak("uctan_uca.csv + yukseklik_uctan.csv", "in {:.0f}% of drives without a fix, {:.0f}% with the altitude of Earth and {:.0f}% with the rotation as well".format(*u3(2)), "After 5 km the rates were {:.0f}%, {:.0f}% and {:.0f}%".format(*u3(5)),
    "and after 10 km all were 99%" if [round(q) for q in u3(10)] == [99] * 3 else "??", "found {:.0f}% of the positions, the search that starts with the band {:.0f}%, and the one that starts with the strip {:.0f}%".format(*u3(2)),
    "After 5 km the three rates were {:.0f}%, {:.0f}% and {:.0f}%".format(*u3(5)), "The band gained {:.0f} points ({:.0f}-{:.0f})".format(*B1), f"The rotation added {R1[0]:.0f} points, with an interval from {eksi(R1[1], 0)} to {R1[2]:.0f}",
    f"raised the rate from {y('yuk_iki', 1):.0f}% to {y('iki_asama', 1):.0f}%", f"found after 2 km from {y('genis', 2):.0f}% to {y('yuk_iki', 2):.0f}%", f"between {min(loo):.0f} and {max(loo):.0f} points",
    "found fewer positions after 5 and 10 km than the band alone" if all(y("serit", q) < y("yukseklik", q) for q in (5, 10)) else "??", f"a median error of {hm.min():.0f}-{hm.max():.0f} m",
    f"it took {su['iki_asama', 5]:.1f} s on average with the strip and {su['yuk_iki', 5]:.1f} s with the band, on one processor core, against {su['genis', 5]:.1f} s", "about five times faster" if round(su['genis', 5] / su['iki_asama', 5]) == 5 else "??")
k = t[t.yontem == "yukseklik"].drop_duplicates(["yer", "tohum"])
_K, s.KAPSAMA = s.KAPSAMA, s.KAPSAMA ** .5                             # kuşak kendi olasılığıyla (0,975) seçilseydi
_f = lambda x: x[x.yontem == "yuk_iki"].set_index(["yer", "tohum", "uzunluk_km"]).hata_m
_a, _b = _f(t), _f(hk.uctan_tablosu())
s.KAPSAMA = _K
bak("yukseklik_uctan.csv", f"while the band missed it in {100 * (~k.icinde.astype(bool)).mean():.1f}%, where {100 * (1 - s.KAPSAMA):.1f}% was intended", f"with {s.KAPSAMA} instead, {(_a != _b).sum()} of the {len(_a)} results would differ")
m = t[t.yontem == "serit"].drop_duplicates(["yer", "tohum"])
m["serit_icinde"], i = m.serit_icinde.astype(bool), i.assign(serit_icinde=i.serit_icinde.astype(bool))
dis = p.merge(i[["yer", "tohum", "uzunluk_km", "serit_icinde"]])
dis = dis[~dis.serit_icinde].groupby("uzunluk_km").agg(n=("serit", "size"), serit=("serit", "sum"), iki=("iki_asama", "sum")).astype(int)
SAY = {8: "Eight", 12: "twelve", 10: "ten"}
bak("uctan_uca.csv", f"in {(~m.serit_icinde).sum()} of the {len(m)} drives, or {100 * (~m.serit_icinde).mean():.1f}%", f"Of the {dis.n[5]} drives of up to 10 km that began outside the strip, {dis.iki[5]} were located after 5 km: {dis.serit[5]} by the search of the strip itself",
    f"and {dis.iki[5] - dis.serit[5]} by the square", f"After 10 km all {dis.iki[10]} were located, {dis.serit[10]} and {dis.iki[10] - dis.serit[10]} in the same way" if dis.iki[10] == dis.n[10] else "??", f"After 2 km only {dis.iki[2]} were")
w = i[~i.dogru]
N = lambda uz: ((w.uzunluk_km == uz) & (w.yer == "NECTRIMI")).sum()
g9 = i[i.yer != "NECTRIMI"].groupby("uzunluk_km").dogru.agg(["sum", "size"])
nek = w[(w.yer == "NECTRIMI") & w.uzunluk_km.isin([5, 10])]
bak("uctan_uca.csv", f"{SAY[N(5)]} of the {SAY[(w.uzunluk_km == 5).sum()]} failures after 5 km" + (", and both failures after 10 km, belong to one site" if N(10) == (w.uzunluk_km == 10).sum() == 2 else "??"),
    f"{g9['sum'][5]} of {g9['size'][5]} drives were located correctly after 5 km and all {g9['size'][10]} after 10 km" if g9['sum'][10] == g9['size'][10] else "??", f"lay {nek.hata_m.min() / 1e3:.0f}-{nek.hata_m.max() / 1e3:.0f} km from the true ones")
i = i.assign(asar=i.maliyet / (i.uzunluk_km * 1000 / s.ADIM / s.ORNEK + 1) > i.uzunluk_km.map(s.UYUM_SINIRI))
k5, k10 = (i[i.uzunluk_km == q] for q in (5, 10))
bak("uctan_uca.csv", f"in all {SAY[len(nek)]} cases" if i.loc[nek.index].asar.all() else "??", f"{k5[~k5.asar].dogru.sum()} of the {(~k5.asar).sum()} that remain after 5 km are correct, and all {(~k10.asar).sum()} after 10 km" if k10[~k10.asar].dogru.all() else "??",
    f"{k5[k5.asar].dogru.sum()} and {k10[k10.asar].dogru.sum()} correct positions are set aside", "The four failures after 5 km at the two mare sites" if (k5[~k5.asar & ~k5.dogru].tur == "deniz").sum() == 4 else "??")

# ---- yerçekimi
c = oku("cekim_uctan_uca", "cekim_uctan_uca_20km")
ic = lambda q: 100 * c[(c.cekim == q) & (c.yontem == "serit")].drop_duplicates(["yer", "tohum"]).serit_icinde.mean()
i2 = lambda q: c[(c.cekim == q) & (c.yontem == "iki_asama") & (c.uzunluk_km == 2)].dogru.sum()
k = pd.read_csv("sonuclar/cekim_sapmasi.csv").iloc[0]
bak("cekim_*.csv", f"by {k.kayma_ortanca_km:.1f} km in the median and by {k.kayma_en_cok_km:.1f} km at most", f"from {100 * m.serit_icinde.mean():.1f}% to {ic('duzeltmesiz'):.1f}% and the correct positions after 2 km from {int(p[p.uzunluk_km == 2].iki_asama.sum())} to {i2('duzeltmesiz')} of 300",
    f"amounts to {k.kalan_ortanca_km:.2f} km in the median and {k.kalan_en_cok_km:.1f} km at most")

# ---- araç hataları
H = hc.topla()["serit"]
r = lambda ad, kat, uz: 100 * H[(H.hata == ad) & (H.kat == kat) & (H.uzunluk_km == uz)].dogru.mean()
k = oku("hata_iki_asama")
k = 100 * k[k.yontem == "iki_asama"].groupby("uzunluk_km").dogru.mean()
z = pd.read_csv("sonuclar/hata_tani.csv").groupby("uzunluk_km").arama_kusuru.agg(["sum", "size"])
b, b0 = oku("hata_benzetim").rename(columns=dict(yer="arazi")), oku("serit")
B = {q: 100 * b[(b.arazi == "deniz") & (b.hata == q) & (b.uzunluk_km == 5)].dogru.mean() for q in ("harita", "yol", "egim", "yon")}
b0 = 100 * b0[(b0.arazi == "deniz") & (b0.yontem == "serit") & (b0.uzunluk_km == 5)].dogru.mean()
bak("hata_*.csv", f"from {r('yol', 1, 2):.0f}% to {r('yol', 5, 2):.0f}% after 2 km and from {r('yol', 1, 5):.0f}% to {r('yol', 5, 5):.0f}% after 5 km",
    f"by no more than {np.ceil(max(abs(r(q, 5, 5) - r(q, 1, 5)) for q in ('yon', 'egim')) - 1e-9):.0f} points", f"after 1 km would nearly double from {r('gok', 1, 1):.0f}% to {r('gok', 0, 1):.0f}%",
    f"reached {k[2]:.0f}% after 2 km, {k[5]:.0f}% after 5 km and {k[10]:.0f}% after 10 km", f"success after 5 km fell to {k[5]:.0f}%", f"{z['size'][10]} of the drives of 10 km were not found although the strip contained them, and in {z['sum'][10]} of these",
    f"after 5 km from {b0:.0f}% to {B['harita']:.0f}%, whereas doubling the error in distance, tilt or heading left it between {min(B[q] for q in ('yol', 'egim', 'yon')):.0f}% and {max(B[q] for q in ('yol', 'egim', 'yon')):.0f}%")

# ---- ilişkili araç hataları
def ek(dosya, kat, uz):
    g = pd.read_csv(f"sonuclar/hata_{dosya}.csv")
    g = g[(g.yontem == "serit") & (g.kat == kat) & (g.uzunluk_km == uz)]
    return round(100 * (g.hata_m < 500).mean() - y("serit", uz))
E2 = lambda d0, k0: [ek(d0, k0, uz) for uz in (1, 2, 5, 10)]
bak("hata_kayma.csv vb.", "that reaches 1° after 5 km changed nothing" if max(map(abs, E2("kayma", 1))) == 0 else "??", f"lowered the strip search only after 10 km, by {-ek('kayma', 3, 10)} points" if max(map(abs, E2("kayma", 3)[:3])) <= 1 else "??",
    "had no effect at 0.1°" if max(map(abs, E2("egim_iliski", .1))) <= 1 else "??", f"at 0.3° it cost {-ek('egim_iliski', .3, 2)} points after 2 km and {-ek('egim_iliski', .3, 5)} after 5 km",
    f"cost {-ek('yol_iliski', .1, 2)} points after 2 km and {-ek('yol_iliski', .1, 5)} after 5 km", f"At 20% they cost {-ek('yol_iliski', .2, 2)} and {-ek('yol_iliski', .2, 5)} points")

R = pd.DataFrame(L)
assert not R.sentence.str.contains("??", regex=False).any(), R[R.sentence.str.contains("??", regex=False)]
cikti = Path(__file__).parent.parent / "tables"
cikti.mkdir(exist_ok=True)
R.to_csv(cikti / "numbers.csv", index=False, encoding="utf-8")
print(len(R), "sayı parçası yazıldı")
