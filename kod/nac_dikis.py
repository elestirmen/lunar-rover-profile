"""NECTRIMI'deki harita bozukluğu hangi üründe? NAC - SLDEM farkındaki yatay dikişin enlemi ve iki ürünün dikişin iki yanındaki pürüzü.

SLDEM2015, 1 x 1 derecelik SELENE karolarından birleştirildi (Barker ve ark. 2016). Kusur SLDEM'deyse dikiş tam sayı bir enlemde
olmalı, kısa dalga pürüzü orada yalnız SLDEM'de değişmeli. Pürüz: 60 m aralıklı ikinci farkın standart sapması, kuzey-güney doğrultusunda.

    python kod/nac_dikis.py        sonuclar/nac_dikis.csv
"""
import numpy as np
import pandas as pd

import nac_sinama as n
import serit as s

ADIM, YARI_KM = 60.0, 8.0


def main(yer="NECTRIMI"):
    m = n.model(yer)
    x, e = m.sinir()
    la, lo = np.arange(e[1], e[0], -ADIM / s.RM), np.arange(x[0], x[1], ADIM / s.RM / np.cos(e.mean()))
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    N = m(LA, LO)
    H, kose = s.harita_kes(e.mean(), x.mean(), s.RM * max(np.ptp(e), np.ptp(x)) / 2 + 2000)
    S = np.where(np.isfinite(N), s.yukseklik(H, kose, LA, LO), np.nan)
    F = N - S
    f = np.log(np.nanstd(F - np.nanmedian(F, axis=1, keepdims=True), axis=1))                # satır satır fark, dikişte sıçrar
    k = int(YARI_KM * 1000 / ADIM)
    sicrama = np.array([abs(np.nanmean(f[i - 33:i]) - np.nanmean(f[i:i + 33])) if 33 <= i < len(f) - 33 else 0 for i in range(len(f))])   # 2 km'lik pencereler
    i = int(np.argmax(sicrama))
    p = {}
    for ad, z in (("nac", N), ("sldem", S)):
        d = np.diff(z, n=2, axis=0)
        for yan, dilim in (("kuzey", d[max(0, i - k):i - 2]), ("guney", d[i + 2:i + k])):
            v = dilim[np.isfinite(dilim)]
            p[f"{ad}_{yan}"] = float(v[np.abs(v) < 60].std())
    r = dict(yer=yer, dikis_enlem=float(np.degrees(la[i])), fark_kuzey_std=float(np.nanstd(F[max(0, i - k):i])), fark_guney_std=float(np.nanstd(F[i:i + k])), **p)
    pd.DataFrame([r]).to_csv("sonuclar/nac_dikis.csv", index=False)
    print({a: b if isinstance(b, str) else round(b, 3) for a, b in r.items()})


if __name__ == "__main__":
    main()
