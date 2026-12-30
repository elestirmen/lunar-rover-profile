"""Seçilen NAC modellerini (sonuclar/nac_adaylari.csv) veri/nac altına indirir ve MD5 ile doğrular.

Arşiv sık istek gelince 429 ile bir saatlik bekleme istiyor. Bu yüzden dosyalar tek tek iner, aralarında beklenir ve
sunucunun Retry-After süresine uyulur. Yarım kalan dosya kaldığı yerden sürer; doğrulananlar md5.csv'ye yazılır.

    python kod/nac_indir.py --once-bekle 3700
"""
import argparse
import csv
import hashlib
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

KLASOR = Path(__file__).parent.parent / "veri" / "nac"
MODEL = ("https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/{0}/NAC_DTM_{0}.TIF")
ARA_S, EN_COK_DENEME = 60, 8


def yaz(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def istek(ad, bas=0, yontem="GET"):
    """429 ve geçici hatalarda bekleyip yeniden dener."""
    for i in range(EN_COK_DENEME):
        try:
            return urlopen(Request(MODEL.format(ad), method=yontem, headers={"Range": f"bytes={bas}-"} if bas else {}),
                           timeout=120)
        except HTTPError as h:
            if h.code not in (429, 500, 502, 503, 504):
                raise
            bekle = int(h.headers.get("Retry-After") or 300) + 60
        except URLError:
            bekle = 120
        yaz(ad, f"sunucu bekletiyor, {bekle} s")
        time.sleep(bekle)
    raise RuntimeError(f"{ad}: {EN_COK_DENEME} denemede olmadı")


def indir(ad):
    """Dosyayı indirir (varsa indirmez) ve arşivin verdiği MD5'i döndürür."""
    son, yarim = KLASOR / f"NAC_DTM_{ad}.TIF", KLASOR / f"NAC_DTM_{ad}.TIF.part"
    if son.exists():
        with istek(ad, yontem="HEAD") as y:
            return y.headers["ETag"].strip('"')
    for _ in range(EN_COK_DENEME):
        bas = yarim.stat().st_size if yarim.exists() else 0
        with istek(ad, bas) as y:
            if bas and y.status != 206:              # sunucu kaldığı yerden vermediyse baştan
                bas = 0
            toplam, md5 = bas + int(y.headers["Content-Length"]), y.headers["ETag"].strip('"')
            try:
                with open(yarim, "ab" if bas else "wb") as f:
                    while p := y.read(1 << 20):
                        f.write(p)
            except (OSError, TimeoutError) as h:
                yaz(ad, "bağlantı koptu:", h)
        if yarim.stat().st_size == toplam:
            yarim.rename(son)
            return md5
        time.sleep(ARA_S)
    raise RuntimeError(f"{ad}: indirme tamamlanamadı")


def md5_hesapla(yol):
    m = hashlib.md5()
    with open(yol, "rb") as f:
        while p := f.read(1 << 24):
            m.update(p)
    return m.hexdigest()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--liste", default="sonuclar/nac_adaylari.csv")
    a.add_argument("--once-bekle", type=int, default=0, help="başlamadan önce beklenecek süre, s")
    a = a.parse_args()
    KLASOR.mkdir(exist_ok=True)
    kayit = KLASOR / "md5.csv"
    tamam = {r["ad"] for r in csv.DictReader(open(kayit, encoding="utf-8"))} if kayit.exists() else set()
    if not kayit.exists():
        kayit.write_text("ad,bayt,md5\n", encoding="utf-8")
    adlar = [r["ad"] for r in csv.DictReader(open(a.liste, encoding="utf-8")) if r["ad"] not in tamam and r.get("secildi", "1") == "1"]
    yaz(f"{len(adlar)} model, önce {a.once_bekle} s beklenecek")
    time.sleep(a.once_bekle)
    for ad in adlar:
        md5, yol = indir(ad), KLASOR / f"NAC_DTM_{ad}.TIF"
        if md5_hesapla(yol) != md5:
            yaz(ad, "MD5 TUTMADI")
            continue
        with open(kayit, "a", encoding="utf-8") as f:
            f.write(f"{ad},{yol.stat().st_size},{md5}\n")
        yaz(ad, "tamam")
        time.sleep(ARA_S)


if __name__ == "__main__":
    main()
