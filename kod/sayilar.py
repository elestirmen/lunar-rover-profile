"""Makalenin metnindeki sayılar: her biri sonuç dosyalarından yeniden hesaplanır ve geçtiği cümle parçasıyla tables/numbers.csv'ye yazılır.

    python kod/sayilar.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import alan_cozumle as ac
import ek_denemeler as ek_
import hata_cozumle as hc
import serit as s
import uydu_cozumle as uc
from cozumle import oku as ilk_oku, toplam_hata
from scipy.stats import beta

import ek_cozumle as hk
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
    f"The strip was sized to contain the rover in about {100 * s.KAPSAMA ** 2:.0f}% of cases", f"so it should contain the rover in {100 * s.KAPSAMA:.1f}%", f"p = {s.KAPSAMA ** 2:.2f} the probability that the strip", "{:.2f}, {:.2f}, {:.2f}, {:.2f} and {:.2f} for drives".format(*s.UYUM_SINIRI.values()), f"Gaussian of {s.HARITA_YUMUSATMA:.0f} m", f"512 pixels per degree or {s.PIKSEL_M:.0f} m")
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
bak("uydu_sinama.csv", f"On {len(G)} satellite images with 3-95% of the disk lit the median rotation error was {G.d.median():.2f}°, against {Y.d.median():.2f}°",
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
bak("alan.csv", f"by {e3.format(*E['deniz'])} in mare and by {e3.format(*E['yayla'])} in highland terrain", f"grew by {E['yayla'][0]:.1f}-{E['deniz'][0]:.1f} km per tenfold increase", f"grows by only {E['yayla'][0]:.1f}-{E['deniz'][0]:.1f} km for each tenfold increase",
    f"within {S['deniz']:.1f} km in mare and {S['yayla']:.1f} km in the highlands", f"removed {100 * (1 - A2['deniz', 'yukseklik'] / 9e4):.0f}% of the square", f"about {round(halka, -3):,.0f} km^2^ at θ = 35°",
    f"would then save about {(E['deniz'][0] * np.log10(halka / A2['deniz', 'dunya']) + E['yayla'][0] * np.log10(halka / A2['yayla', 'dunya'])) / 2:.1f} km",
    "another factor of three to five" if (round(A2['deniz', 'yukseklik'] / A2['deniz', 'dunya']), round(A2['yayla', 'yukseklik'] / A2['yayla', 'dunya'])) == (3, 5) else "??")
K, _ = hk.alan_farklari()
ar_ = lambda x: f"{x[0]:.1f} km (" + (f"{eksi(x[1])} to {x[2]:.1f}" if x[1] < 0 else f"{x[1]:.1f}-{x[2]:.1f}") + ")"
k3 = lambda a, b: (K["deniz", a, b], K["yayla", a, b])
d1, y1 = k3("kare_300", "yukseklik")
d2, y2 = k3("yukseklik", "dunya")
d3, y3 = k3("dunya", "yildiz")
pay = {ar: K[ar, "kare_300", "yukseklik"][0] / K[ar, "kare_300", "yildiz"][0] for ar in S}
bak("alan.csv + yukseklik_alan.csv", f"shortened the drive by {ar_(d1)} in mare and by {ar_(y1)} in the highlands", f"added {ar_(d2)} and {ar_(y2)}", f"a further {ar_(d3)} and {ar_(y3)}",
    f"about half of what the star camera brings in mare and three fifths" if (round(20 * pay["deniz"]), round(5 * pay["yayla"])) == (10, 3) else "??", "brought at least half of what a star camera brings" if min(pay.values()) >= .5 else "??",
    f"in at most {o.kacan.max():.1f}% of the cases")

# ---- yön bilinmiyorsa ve gök bilgisi olasılık olarak
Y_ = ek_.yon()
f_ = {ar: [Y_[ar, k][2] for k in (10, 30, 100)] for ar in ("deniz", "yayla")}
uc_ = lambda q: "{0[0]:.1f} km ({0[1]:.1f}-{0[2]:.1f}), {1[0]:.1f} km ({1[1]:.1f}-{1[2]:.1f}) and {2[0]:.1f} km ({2[1]:.1f}-{2[2]:.1f})".format(*q)
enaz, encok = (g(q[0] for v in f_.values() for q in v) for g in (min, max))
tum = {ar: np.polyval(np.polyfit(np.log10([1e2, 9e2, 1e4]), [Y_[ar, k][1][0] for k in (10, 30, 100)], 1), np.log10(9e4)) for ar in f_}
bak("yon_alan*.csv", f"grew by {uc_(f_['deniz'])} in mare and by {uc_(f_['yayla'])} in the highlands", f"Even within a square of 100 km a drive of {Y_['deniz', 100][1][0]:.1f} km", f"would need about {tum['deniz']:.0f} km in mare and {tum['yayla']:.0f} km in the highlands",
    f"becomes {enaz:.1f}-{encok:.1f} km longer", f"for a reliable match by {enaz:.1f}-{encok:.1f} km", f"{Y_['deniz', 100][3]} in the last row", f"for {Y_['deniz', 100][3]} drives in each terrain")
O_ = ek_.olasilik_alan()
od, oy, zd, zy = O_["deniz"]["donukluk"][2], O_["yayla"]["donukluk"][2], O_["deniz"]["yildiz"][2], O_["yayla"]["yildiz"][2]
sifir = lambda x: (x[0], abs(x[1]) if abs(x[1]) < .05 else x[1], x[2])
bak("olasilik_alan.csv", f"the rotation gained more, {ar_(sifir(od))} and {ar_(sifir(oy))}, and the star camera a further {ar_(zd)} and {ar_(zy)}",
    f"the altitude of Earth shortened it by {d1[0]:.1f} km, the rotation by a further {min(d2[0], y2[0]):.1f}-{max(od[0], oy[0]):.1f} km, and a star camera by {min(y3[0], zy[0]):.1f}-{max(d3[0], zd[0]):.1f} km more" if False else f"the altitude shortened it by {d1[0]:.1f} km, a known heading by {enaz:.1f}-{encok:.1f} km" if round(d1[0], 1) == round(y1[0], 1) else "??",
    f"The altitude shortens it by {d1[0]:.1f} km" if round(d1[0], 1) == round(y1[0], 1) else "??", f"adds {d2[0]:.1f} km when it limits the area and {od[0]:.1f} km when it is used as a probability" if (round(d2[0], 1), round(od[0], 1)) == (round(y2[0], 1), round(oy[0], 1)) else "??")
import olasilik_denemesi as od_
nu, olc = od_.donukluk_dagilimi()
bak("olasilik_denemesi.py", f"within {od_.YARI} standard deviations of the measured altitude", f"({nu:.1f} degrees of freedom, scale {np.degrees(olc):.2f}°)")
# ---- 3. soru: uçtan uca, deniz ve yayla ayrı
from nac_sinama import DENIZ, KUZEY, YER
oku = lambda *y: pd.concat([pd.read_csv(f"sonuclar/{q}.csv") for q in y], ignore_index=True).assign(dogru=lambda x: x.hata_m < 500, tur=lambda x: np.where(x.yer.isin(DENIZ), "deniz", "yayla"))
t, p, (os_, of_), y90 = hk.uctan_tablosu(), ek_.genis_tablo(), ek_.olasilik_uctan(), ek_.yol90()
y = lambda m, uz, tur: 100 * p[(p.uzunluk_km == uz) & (p.tur == tur)][m].mean()
yz = lambda x: f"{x[0]:.0f} points ({eksi(x[1], 0)}" + (" to " if x[1] <= -.5 else "-") + f"{x[2]:.0f})"
Ya, De = ("genis", "kusak_kare", "serit_kare", "donukluk"), "deniz"
km9 = lambda x: f"{x[0]:.1f} km ({x[1]:.1f}-{x[2]:.1f})"
r0 = lambda uz, tur, *m: [round(y(q, uz, tur)) for q in m]
yol_n = t[t.yontem == "genis"].drop_duplicates(["yer", "tohum"])
bak("nac_sinama.py", f"At {len(YER)} sites the rover drove", f"{dict([(24, 'Twenty-four'), (8, 'Eight')])[len(DENIZ)]} sites lie on mare and {dict([(8, 'eight')])[len(YER) - len(DENIZ)]} on highlands", f"{len(KUZEY)} mare sites in the adjoining tile",
    f"the {t[t.uzunluk_km == 20].yer.nunique()} sites with long passable tracks another 20 drives of 20 km, {len(yol_n):,} in all")
es = t[(t.uzunluk_km >= 5) & t.yontem.isin(["genis", "iki_asama", "yuk_iki"])].hata_m.between(500, 1000)
ia = pd.read_csv("sonuclar/iki_asama.csv")
ia = 100 * (ia[(ia.arazi == "deniz") & (ia.yontem == "iki_asama") & (ia.uzunluk_km == 5)].hata_m < 500).mean()
A = {(q, uz): y(q, uz, tur) for tur in ("yayla",) for q in Ya for uz in (1, 2, 5, 10)}
B = {(q, uz): y(q, uz, De) for q in (*Ya, "yukseklik") for uz in (1, 2, 5, 10)}
bak("uctan_uca.csv + yukseklik_uctan.csv + olasilik_uctan.csv",
    "On highlands, {:.0f}% of positions were found after 2 km with the heading alone, {:.0f}% with the altitude as well and {:.0f}% when the rotation was used as a probability".format(A["genis", 2], A["kusak_kare", 2], A["donukluk", 2]),
    "On highlands, the search of the square alone found {:.0f}% of the positions after 2 km, the search that starts with the band {:.0f}%, and the one that starts with the strip {:.0f}%".format(*(A[q, 2] for q in Ya[:3])),
    "On maria the same searches found {:.0f}%, {:.0f}% and {:.0f}%".format(*(B[q, 2] for q in Ya[:3])),
    f"The band gained {yz(of_['yayla', 2, 'kusak_kare', 'genis'])} on highlands and {yz(of_[De, 2, 'kusak_kare', 'genis'])} on maria",
    f"As a limit the rotation added {yz(of_['yayla', 2, 'serit_kare', 'kusak_kare'])} and {yz(of_[De, 2, 'serit_kare', 'kusak_kare'])}",
    f"altitude and rotation together found {A['donukluk', 2]:.0f}% and {B['donukluk', 2]:.0f}% after 2 km, {yz(of_['yayla', 2, 'donukluk', 'yukseklik'])} and {yz(of_[De, 2, 'donukluk', 'yukseklik'])} more than the altitude",
    "The altitude used in this way did no better than the band up to 5 km" if all(of_[tur, uz, "yukseklik", "kusak_kare"][1] <= 0 for tur in ("yayla", De) for uz in (1, 2, 5)) else "??", f"doubling it to 1 km would change {100 * es.mean():.1f}% of the results from 5 km onwards", f"there the two-step search found {ia:.0f}% after 5 km",
    f"On highlands {A['genis', 5]:.0f}% of the positions were found after 5 km without any fix of the position", f"As a limit the rotation gained no more than {max(of_[q, 2, 'serit_kare', 'kusak_kare'][0] for q in ('yayla', De)):.0f} points after 2 km. As a probability it gained {of_['yayla', 2, 'donukluk', 'yukseklik'][0]:.0f} points on highlands and {of_[De, 2, 'donukluk', 'yukseklik'][0]:.0f} on maria",
    f"After 5 km the rates were {min(A[q, 5] for q in Ya):.0f}-{max(A[q, 5] for q in Ya):.0f}% on highlands, where the rotation no longer mattered" if of_["yayla", 5, "donukluk", "yukseklik"][0] == 0 else "??",
    "On maria they were {:.0f}% for the square, {:.0f}% and {:.0f}% for the searches that start with the band and the strip, and {:.0f}% with both observations as probabilities".format(*(B[q, 5] for q in Ya)),
    f"where the rotation still added {yz(of_[De, 5, 'donukluk', 'yukseklik'])}", f"After 10 km the rates were at least {np.floor(min(A[q, 10] for q in Ya)):.0f}% on highlands and {min(B[q, 10] for q in Ya):.0f}-{max(B[q, 10] for q in Ya):.0f}% on maria",
    f"On maria the rates were {B['genis', 2]:.0f}%, {B['kusak_kare', 2]:.0f}% and {B['donukluk', 2]:.0f}% after 2 km, {B['genis', 5]:.0f}-{B['donukluk', 5]:.0f}% after 5 km and {B['genis', 10]:.0f}-{B['donukluk', 10]:.0f}% after 10 km",
    f"after 5 km at least {np.floor(min(A[q, 5] for q in Ya)):.0f}%",
    f"90% success on highlands took {km9(y90['yayla', 'genis'])} with the heading alone, {km9(y90['yayla', 'kusak_kare'])} with the band and {km9(y90['yayla', 'donukluk'])} with both observations as probabilities",
    f"On maria it took {y90[De, 'donukluk'][0]:.1f} km even with both observations, and the square alone did not reach it within 10 km" if not np.isfinite(y90[De, "genis"][0]) else "??",
    f"raised the share of positions found after 2 km from {A['genis', 2]:.0f}% to {A['kusak_kare', 2]:.0f}% on highlands and from {B['genis', 2]:.0f}% to {B['kusak_kare', 2]:.0f}% on maria, and the rotation, as a probability, to {A['donukluk', 2]:.0f}% and {B['donukluk', 2]:.0f}%")
i20 = {tur: 100 * p[(p.uzunluk_km == 20) & (p.tur == tur)][["genis", "serit_kare"]].mean() for tur in ("yayla", De)}
bak("uctan_uca_20km.csv", f"After 20 km the two-step search found {i20[De].serit_kare:.0f}% on maria and {i20['yayla'].serit_kare:.0f}% on highlands")
i = t[t.yontem == "iki_asama"]
hm = i[i.dogru].groupby("uzunluk_km").hata_m.median()
su = t.groupby(["yontem", "uzunluk_km"]).sure_s.mean()
loo = lambda tur, uz: [100 * (g.kusak_kare - g.genis).mean() for g in (p[(p.uzunluk_km == uz) & (p.tur == tur) & (p.yer != q)] for q in p[p.tur == tur].yer.unique())]
bak("uctan_uca.csv", f"a median error of {hm.min():.0f}-{hm.max():.0f} m", f"between {min(loo('yayla', 2)):.0f} and {max(loo('yayla', 2)):.0f} points on highlands and between {min(loo(De, 2)):.0f} and {max(loo(De, 2)):.0f} on maria",
    f"it took {su['iki_asama', 5]:.1f} s on average with the strip and {su['yuk_iki', 5]:.1f} s with the band, on one processor core, against {su['genis', 5]:.1f} s", "about seven times faster" if round(su["genis", 5] / su["iki_asama", 5]) == 7 else "??")

# yerin pürüzü
Z = ek_.yer_ozeti()
from scipy.stats import spearmanr
az, cok = Z[Z.oran < 1.3], Z[Z.oran > 5]
w10 = i[(i.uzunluk_km == 10) & ~i.dogru & (i.tur == De)].groupby("yer").size().sort_values()
SAY = {2: "two", 3: "three", 4: "four", 8: "eight", 9: "nine", 10: "ten"}
bak("yer_ozeti", f"(rank correlation {spearmanr(Z.oran, Z[5])[0]:.2f})", f"from {az[5].min():.0f}-{az[5].max():.0f}% at the {SAY[len(az)]} sites where the relief was less than 1.3 times the map error to 100% at the {SAY[len(cok)]} sites where it was more than five times as large" if cok[5].min() == 100 else "??",
    f"Three flat sites, at Lunokhod 2, at Cauchy and on a rille in Mare Serenitatis, account for {w10[-3:].sum()} of the {w10.sum()} failures on maria after 10 km" if set(w10.index[-3:]) == {"LUNOKHOD2", "CAUCHY", "RILLERDGE"} else "??",
    f"{Z[Z.tur == De].puruz.min():.0f}-{Z[Z.tur == De].puruz.max():.0f} m on maria and {Z[Z.tur == 'yayla'].puruz.min():.0f}-{Z[Z.tur == 'yayla'].puruz.max():.0f} m on highlands", f"the map error was {Z.fark.median():.1f} m in the median")

w20 = i[(i.uzunluk_km == 20) & ~i.dogru & (i.tur == De)].groupby("yer").size()
duz = int(w20.reindex(["LUNOKHOD2", "CAUCHY", "RILLERDGE"]).fillna(0).sum())
bak("uctan_uca_20km.csv", f"After 20 km {duz} of the {w20.sum()} failures that remained on maria were at the same three sites, which lost {duz} of their 60 drives")

# şeridin ve kuşağın kaçırdıkları, geniş aramanın payı
k = t[t.yontem == "yukseklik"].drop_duplicates(["yer", "tohum"])
_K, s.KAPSAMA = s.KAPSAMA, s.KAPSAMA ** .5                             # kuşak kendi olasılığıyla (0,975) seçilseydi
_f = lambda x: x[x.yontem == "yuk_iki"].set_index(["yer", "tohum", "uzunluk_km"]).hata_m
_a, _b = _f(t), _f(hk.uctan_tablosu())
s.KAPSAMA = _K
bak("yukseklik_uctan.csv", f"The band missed it in {(~k.icinde.astype(bool)).sum()}, or {100 * (~k.icinde.astype(bool)).mean():.1f}%, where {100 * (1 - s.KAPSAMA):.1f}% was intended", f"with {s.KAPSAMA} instead, {((_a < 500) != (_b < 500)).sum()} of the {len(_a):,} results would change between correct and wrong",
    f"changes it by no more than {-2 * np.log(1 - pd.concat([pd.read_csv(f'sonuclar/{q}.csv') for q in ('yukseklik_uctan', 'yukseklik_uctan_20km')]).alan_km2.max() / 9e4):.2f}")
m = t[t.yontem == "serit"].drop_duplicates(["yer", "tohum"])
m["serit_icinde"], i = m.serit_icinde.astype(bool), i.assign(serit_icinde=i.serit_icinde.astype(bool))
dis = p.merge(i[["yer", "tohum", "uzunluk_km", "serit_icinde"]])
dis = dis[~dis.serit_icinde & (dis.uzunluk_km <= 10)].groupby(["tur", "uzunluk_km"]).agg(n=("serit", "size"), serit=("serit", "sum"), iki=("serit_kare", "sum")).astype(int)
bz = p[(p.serit == 1) & (p.serit_kare == 0)].groupby("uzunluk_km").size()
bak("uctan_uca.csv", f"The rover was outside the strip in {(~m.serit_icinde).sum()} of the {len(m):,} drives, or {100 * (~m.serit_icinde).mean():.1f}%",
    f"All {dis.n['yayla', 5]} highland drives of up to 10 km that began outside the strip were located after 5 km, {dis.serit['yayla', 5]} of them by the search of the strip itself" if dis.n["yayla", 5] == dis.iki["yayla", 5] else "??",
    f"On maria {dis.iki[De, 5]} of {dis.n[De, 5]} were located after 5 km and {dis.iki[De, 10]} after 10 km", f"in {bz.get(5, 0)} drives after 5 km and in {bz.get(10, 0)} after 10 km",
    "better than the strip alone from 5 km onwards" if all(y("serit_kare", q, tur) > y("serit", q, tur) for q in (5, 10) for tur in ("yayla", De)) else "??",
    f"{100 * m.karo_disi.mean():.1f}% of the area of the strips lay outside the two tiles and could not be searched" if "karo_disi" in m else "??")

# yanlışlar
w = i[~i.dogru]
i = i.assign(asar=i.maliyet / (i.uzunluk_km * 1000 / s.ADIM / s.ORNEK + 1) > i.uzunluk_km.map(s.UYUM_SINIRI))
yk = {uz: i[(i.uzunluk_km == uz) & (i.tur == "yayla")] for uz in (5, 10)}
dk = {uz: i[(i.uzunluk_km == uz) & (i.tur == De)] for uz in (5, 10)}
nek = w[(w.tur == "yayla") & w.uzunluk_km.isin([5, 10])]
bak("uctan_uca.csv", "On highlands all eight failures after 5 km and both after 10 km belong to one site on the rim of Nectaris" if set(nek.yer) == {"NECTRIMI"} and nek.groupby("uzunluk_km").size().to_dict() == {5: 8, 10: 2} else "??",
    f"The wrong places there lay {nek.hata_m.min() / 1e3:.0f}-{nek.hata_m.max() / 1e3:.0f} km from the true ones, but in all ten cases even the best fit exceeded the limit" if i.loc[nek.index].asar.all() and len(nek) == 10 else "??",
    f"{(~dk[5].dogru & ~dk[5].asar).sum()} of the {(~dk[5].dogru).sum()} failures after 5 km fitted well", f"it also sets aside {100 * i[i.dogru & i.asar & (i.uzunluk_km == 5)].shape[0] / i[i.dogru & (i.uzunluk_km == 5)].shape[0]:.0f}% of the correct positions after 5 km and {100 * i[i.dogru & i.asar & (i.uzunluk_km == 10)].shape[0] / i[i.dogru & (i.uzunluk_km == 10)].shape[0]:.0f}% after 10 km")
lu = w[(w.yer == "LUNOKHOD2") & (w.uzunluk_km == 5)].sort_values("hata_m")                        # Şekil 5c'nin yolu
lu = lu.iloc[len(lu) // 2]
bak("uctan_uca.csv", f"the failure with the median error at Lunokhod 2 (Fig. 5c), the map {lu.hata_m / 1e3:.1f} km from the true position follows the recorded profile more closely than the map at the true one, with a cost J of {lu.maliyet:.1f} against {lu.gercek_maliyet:.1f}" if lu.maliyet < lu.gercek_maliyet else "??")
E10 = ek_.ayrim(10)
bak("ek_denemeler.ayrim", f"Where this margin in J exceeded 10, {E10[De, 5][1]} of {E10[De, 5][0]} positions on maria and {E10['yayla', 5][1]} of {E10['yayla', 5][0]} on highlands were correct after 5 km, and {E10[De, 10][1]} of {E10[De, 10][0]} and {E10['yayla', 10][1]} of {E10['yayla', 10][0]} after 10 km",
    f"On maria {100 * E10[De, 5][0] / E10[De, 5][2]:.0f}% of the drives reached the margin after 5 km and {100 * E10[De, 10][0] / E10[De, 10][2]:.0f}% after 10 km")
dk_ = pd.read_csv("sonuclar/nac_dikis.csv").iloc[0]
bak("nac_dikis.csv", f"The disagreement begins at {abs(dk_.dikis_enlem):.1f}° S", f"The elevations of SLDEM2015 change their roughness across this line, from {dk_.sldem_kuzey:.1f} to {dk_.sldem_guney:.1f} m, whereas those of the NAC model do not ({dk_.nac_kuzey:.1f} m on both sides)" if round(dk_.nac_kuzey, 1) == round(dk_.nac_guney, 1) else "??",
    f"from {dk_.fark_kuzey_std:.1f} to {dk_.fark_guney_std:.1f} m")

# ---- yerçekimi
c = oku("cekim_uctan_uca", "cekim_uctan_uca_20km")
ic = lambda q: 100 * c[(c.cekim == q) & (c.yontem == "serit")].drop_duplicates(["yer", "tohum"]).serit_icinde.mean()
i2 = lambda q, tur: 100 * c[(c.cekim == q) & (c.yontem == "iki_asama") & (c.uzunluk_km == 2) & (c.tur == tur)].dogru.mean()
k = pd.read_csv("sonuclar/cekim_sapmasi.csv").set_index("yer")
k = k.loc[["karonun tamamı", "kuzey karonun tamamı"]]
uc3 = 100 * c[c.yontem == "serit"].drop_duplicates(["yer", "tohum", "cekim"]).groupby(["yer", "cekim"]).serit_icinde.mean().unstack()
KOTU = uc3[uc3.duzeltmesiz <= 80].index
bak("cekim_*.csv", f"by {k.kayma_ortanca_km.min():.1f}-{k.kayma_ortanca_km.max():.1f} km in the median and by {k.kayma_en_cok_km.max():.1f} km at most", f"from {100 * m.serit_icinde.mean():.1f}% to {ic('duzeltmesiz'):.1f}%", f"with the correction it was {ic('duzeltmeli'):.1f}%",
    f"the correct positions after 2 km from {y('serit_kare', 2, 'yayla'):.0f}% to {i2('duzeltmesiz', 'yayla'):.0f}% on highlands and from {y('serit_kare', 2, De):.0f}% to {i2('duzeltmesiz', De):.0f}% on maria",
    f"amounts to {k.kalan_ortanca_km.max():.2f} km in the median and {k.kalan_en_cok_km.max():.1f} km at most")
YERCEKIMI = (sorted(KOTU), uc3.loc[KOTU].round(0))
bak("cekim_*.csv", f"The average hides {dict([(5, 'five')])[len(KOTU)]} sites with larger shifts, where the share fell to {uc3.duzeltmesiz[KOTU].min():.0f}-{uc3.duzeltmesiz[KOTU].max():.0f}%, from {uc3.duzeltmeli[KOTU].min():.0f}-{uc3.duzeltmeli[KOTU].max():.0f}% with the correction")

# ---- araç hataları (yalnız şerit araması)
H = hc.topla()["serit"].assign(tur=lambda x: np.where(x.yer.isin(DENIZ), "deniz", "yayla"))
r = lambda ad, kat, uz, tur: 100 * H[(H.hata == ad) & (H.kat == kat) & (H.uzunluk_km == uz) & (H.tur == tur)].dogru.mean()
h2 = lambda ad, a, b, uz: f"from {r(ad, a, uz, 'yayla'):.0f}% to {r(ad, b, uz, 'yayla'):.0f}% on highlands and from {r(ad, a, uz, De):.0f}% to {r(ad, b, uz, De):.0f}% on maria"
z = pd.read_csv("sonuclar/hata_tani.csv").groupby("uzunluk_km").arama_kusuru.agg(["sum", "size"])
b, b0 = pd.read_csv("sonuclar/hata_benzetim.csv").rename(columns=dict(yer="arazi")).assign(dogru=lambda x: x.hata_m < 500), pd.read_csv("sonuclar/serit.csv").assign(dogru=lambda x: x.hata_m < 500)
B_ = {q: 100 * b[(b.arazi == "deniz") & (b.hata == q) & (b.uzunluk_km == 5)].dogru.mean() for q in ("harita", "yol", "egim", "yon")}
b0 = 100 * b0[(b0.arazi == "deniz") & (b0.yontem == "serit") & (b0.uzunluk_km == 5)].dogru.mean()
en = lambda q, tur, uz=5: r(q, 1, uz, tur) - r(q, 5, uz, tur)
bak("hata_*.csv", f"it lowered the success of the strip search after 5 km {h2('yol', 1, 5, 5)}", f"heading cost {en('yon', 'yayla'):.0f} and {en('yon', De):.0f} points and tilt while driving {en('egim', 'yayla'):.0f} and {en('egim', De):.0f} points",
    f"without this error, success after 1 km would rise {h2('gok', 1, 0, 1)}", f"reached {y('tekerlek', 5, 'yayla'):.0f}% on highlands and {y('tekerlek', 5, De):.0f}% on maria after 5 km, and {y('tekerlek', 10, 'yayla'):.0f}% and {y('tekerlek', 10, De):.0f}% after 10 km",
    f"{z['size'][10]} of the drives of 10 km were not found although the strip contained them, and in {z['sum'][10]} of these",
    f"after 5 km from {b0:.0f}% to {B_['harita']:.0f}%, whereas doubling the error in distance, tilt or heading left it between {min(B_[q] for q in ('yol', 'egim', 'yon')):.0f}% and {max(B_[q] for q in ('yol', 'egim', 'yon')):.0f}%")

# ---- temel hatalara eklenen hatalar
def ek(dosya, kat, uz, tur):
    g = pd.read_csv(f"sonuclar/hata_{dosya}.csv")
    g = g[(g.yontem == "serit") & (g.kat == kat) & (g.uzunluk_km == uz) & (g.yer.isin(DENIZ) == (tur == De))]
    assert len(g) == (p[(p.uzunluk_km == uz) & (p.tur == tur)].shape[0]), dosya
    return 100 * (g.hata_m < 500).mean() - y("serit", uz, tur)
E2 = {(d_, k_, uz, tur): ek(d_, k_, uz, tur) for d_, K_ in dict(kayma=(1, 3), egim_iliski=(.1, .3), yol_iliski=(.1, .2), egim_buyuk=(.5, 1), yuruyus=(1, 3, 5), egim_sabit=(.5,), yokus=(.02,)).items() for k_ in K_ for uz in (1, 2, 5, 10) for tur in ("yayla", De)}
if __name__ == "__main__":
    print("\nEklenen hatalar, puan (yayla / deniz; 1, 2, 5, 10 km):")
    for d_, k_ in dict.fromkeys(q[:2] for q in E2):
        print(f"  {d_} {k_}: " + "  ".join(f"{E2[d_, k_, uz, 'yayla']:+.0f}/{E2[d_, k_, uz, De]:+.0f}" for uz in (1, 2, 5, 10)))
    print("yerçekiminde en çok düşen yerler\n", YERCEKIMI[1].to_string())
son = lambda d_, k_, uz: f"{abs(round(E2[d_, k_, uz, 'yayla']))} and {-E2[d_, k_, uz, De]:.0f} points"
seri = lambda d_, k_, uz: (y("serit", uz, "yayla") + E2[d_, k_, uz, "yayla"], y("serit", uz, De) + E2[d_, k_, uz, De])
bak("hata_yuruyus.csv vb.", f"that reached 3° after 5 km cost the strip search {son('yuruyus', 3, 5)} on highlands and maria after 5 km and {son('yuruyus', 3, 10)} after 10 km", f"One of 5° cost {son('yuruyus', 5, 5)} and {son('yuruyus', 5, 10)}",
    f"A slope error of 0.5° that stays correlated over 500 m lowered the success after 5 km from {y('serit', 5, 'yayla'):.0f}% to {seri('egim_buyuk', .5, 5)[0]:.0f}% on highlands and from {y('serit', 5, De):.0f}% to {seri('egim_buyuk', .5, 5)[1]:.0f}% on maria, and one of 1° to {seri('egim_buyuk', 1, 5)[0]:.0f}% and {seri('egim_buyuk', 1, 5)[1]:.0f}%",
    f"at 0.3° it cost {son('egim_iliski', .3, 5)}", f"A constant slope error of 0.5° cost {son('egim_sabit', .5, 5)}", f"with a distance error of 10% correlated over 500 m, cost {son('yol_iliski', .1, 5)} and at 20% {son('yol_iliski', .2, 5)}",
    f"Slip of 2% per degree of slope, uphill only, cost {son('yokus', .02, 2)} after 2 km and {son('yokus', .02, 5)} after 5 km", f"already removes a third of the correct positions" if round(-3 * E2["egim_iliski", .3, 5, De] / y("serit", 5, De)) == 1 else "??")

R = pd.DataFrame(L)
assert not R.sentence.str.contains("??", regex=False).any(), R[R.sentence.str.contains("??", regex=False)]
cikti = Path(__file__).parent.parent / "tables"
cikti.mkdir(exist_ok=True)
R.to_csv(cikti / "numbers.csv", index=False, encoding="utf-8")
print(len(R), "sayı parçası yazıldı")
