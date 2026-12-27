"""Seçilen uydu görüntülerini (sonuclar/uydu_adaylari.csv) veri/uydu altına indirir, boyut ve MD5 ile doğrular.

Kaynak NOAA'nın AWS'deki açık kovaları. Yarım kalan indirme yeniden çalıştırılınca tamamlanır; doğrulanan dosyalar
veri/uydu/liste.csv'ye yazılır. GOES görüntüsü tek dosya, Himawari görüntüsü on parçadır.

    python kod/uydu_indir.py
"""
import argparse
import csv
import hashlib
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

from uydu_sec import UYDU, onek

KLASOR = Path(__file__).parent.parent / "veri" / "uydu"
kilit = threading.Lock()


def dosyalar(uydu, zaman):
    """Bir görüntünün arşivdeki dosyaları: (anahtar, bayt, MD5 ya da None)."""
    t = datetime.strptime(zaman, "%Y-%m-%dT%H:%MZ")
    with urlopen(f"https://{UYDU[uydu][0]}.s3.amazonaws.com/?list-type=2&prefix={onek(uydu, t)}", timeout=60) as y:
        x = y.read().decode()
    r = []
    for k in re.findall(r"<Contents>(.*?)</Contents>", x, re.S):
        e = re.search(r"<ETag>(?:&quot;|\")?([0-9a-f-]+)", k)[1]
        r.append((re.search(r"<Key>(.*?)</Key>", k)[1], int(re.search(r"<Size>(\d+)</Size>", k)[1]), None if "-" in e else e))
    return r


def indir(uydu, zaman, anahtar, bayt, md5):
    yol = KLASOR / uydu / anahtar.split("/")[-1]
    for deneme in range(6):
        try:
            if not (yol.exists() and yol.stat().st_size == bayt):
                gecici = yol.with_suffix(yol.suffix + ".part")
                with urlopen(f"https://{UYDU[uydu][0]}.s3.amazonaws.com/{anahtar}", timeout=60) as y, open(gecici, "wb") as f:
                    while p := y.read(1 << 20):
                        f.write(p)
                gecici.replace(yol)
            m = hashlib.md5()
            with open(yol, "rb") as f:
                while p := f.read(1 << 22):
                    m.update(p)
            if yol.stat().st_size == bayt and md5 in (None, m.hexdigest()):
                return dict(uydu=uydu, zaman=zaman, dosya=yol.name, bayt=bayt, md5=m.hexdigest(), dogrulama="md5" if md5 else "boyut")
            yol.unlink()                                 # bozuk indi: baştan
        except OSError as h:
            print(time.strftime("%H:%M:%S"), yol.name, "yeniden denenecek:", h, flush=True)
        time.sleep(5 * (deneme + 1))
    raise RuntimeError(f"{anahtar} indirilemedi")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--liste", default="sonuclar/uydu_adaylari.csv")
    p.add_argument("--baglanti", type=int, default=4)
    a = p.parse_args()
    g = [(r["uydu"], r["zaman"]) for r in csv.DictReader(open(a.liste, encoding="utf-8"))]
    for u in {u for u, _ in g}:
        (KLASOR / u).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.baglanti) as h:
        isler = [(u, z, *d) for (u, z), L in zip(g, h.map(lambda x: dosyalar(*x), g)) for d in L]
        toplam, inen, t0, satir = sum(x[3] for x in isler), 0, time.time(), []
        print(f"{len(g)} görüntü, {len(isler)} dosya, {toplam / 1e9:.2f} GB", flush=True)
        for i, f in enumerate(as_completed([h.submit(indir, *x) for x in isler]), 1):
            r = f.result()
            satir.append(r)
            inen += r["bayt"]
            if i % 40 == 0 or i == len(isler):
                print(f"{time.strftime('%H:%M:%S')}  {i}/{len(isler)} dosya, {inen / 1e9:.2f} GB, {inen / 1e6 / (time.time() - t0):.0f} MB/s", flush=True)
    with open(KLASOR / "liste.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, satir[0].keys())
        w.writeheader()
        w.writerows(sorted(satir, key=lambda r: (r["uydu"], r["zaman"], r["dosya"])))
    print("bitti:", {k: sum(r["dogrulama"] == k for r in satir) for k in ("md5", "boyut")})


if __name__ == "__main__":
    main()
