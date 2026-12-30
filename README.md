# Lunar rover profile matching

Code and result tables for the study "Locating a lunar rover by the elevation profile of its own drive: how much must the sky contribute?" by Ahmet Ertuğrul Arık (Cappadocia University, [ORCID 0000-0002-7952-4311](https://orcid.org/0000-0002-7952-4311)). The manuscript has not been published yet.

A rover that has lost its position on the Moon can match the ups and downs of its own drive to an orbital elevation map. The shorter the drive, the smaller the area that may be searched. An image of Earth and a tilt sensor give a reference for the heading and cut this area to a band (from the altitude of Earth) or to a strip (from the altitude and the rotation of the lit disk). The study measures how much each piece of celestial information shortens the drive that is needed. The rover is simulated. The errors of the image matching were measured on satellite images, and the terrain at 32 sites, 24 of them on mare, comes from LROC NAC models that are searched in SLDEM2015.

File names, code comments, printed output and column names are in Turkish; the files in `tables` are in English. [DEVELOPMENT.md](DEVELOPMENT.md) states which data were used to choose the settings, which to test them, and what was added after results were known.

## Contents

| Folder | Content |
|---|---|
| `tables` | `Table_1.csv` ... `Table_5.csv`: tables of the article (the last is its Table B.1, the test sites). `numbers.csv`: the numbers in its text, with the file each comes from |
| `sonuclar` | Results, one row per trial (list below) |
| `kod` | Scripts |
| `girdiler` | Names, sizes and MD5 sums of the NAC models and satellite images used |
| `veri` | `harita_hatasi`: 4 km windows of NAC models and SLDEM2015 from which the map error was measured. Raw data go here as well and are not included |

| Files in `sonuclar` | Content | Script |
|---|---|---|
| `ilk_deneme.csv` | 900 synthetic images of Earth: 300 places and dates, three cameras | `calistir.py` |
| `uydu_adaylari.csv`, `uydu_gelistirme.csv`, `uydu_sinama.csv`, `uydu_tek_hata.csv` | Satellite images: the 120 images, development set, test set, repetitions of the one gross error | `uydu_sec.py`, `uydu_sinama.py`, `uydu_tek_hata.py` |
| `uydu_dunya.csv` | Errors of the 59 images at ordinary phases, as used in the joint test | `uydu_cozumle.py` |
| `uydu_oturma.csv` | Coastlines of the satellite images against the map | `uydu_denetle.py` |
| `harita_hatasi.csv`, `nac_harita_farki.csv` | Difference between SLDEM2015 and NAC models: 18 windows, and along the drives | `harita_hatasi.py`, `nac_harita_farki.py` |
| `alan.csv`, `alan_hata2.csv`, `yukseklik_alan.csv` | Effect of the search area in simulated drives; the last file holds the band | `alan_denemesi.py`, `yukseklik_denemesi.py` |
| `yon_alan.csv`, `yon_alan_100.csv` | The same drives and squares of 10, 30 and 100 km when the heading is unknown | `yon_denemesi.py` |
| `olasilik_alan.csv`, `olasilik_uctan.csv`, `olasilik_gelistirme.csv` | Altitude and rotation used as probabilities: simulated drives, joint test, development drives | `olasilik_denemesi.py` |
| `serit.csv`, `serit_hata2.csv`, `iki_asama.csv`, `iki_asama_hata2.csv` | Strip and two-step search in simulated drives | `serit_calistir.py` |
| `nac_adaylari.csv`, `nac_adaylari_kuzey.csv`, `nac_denetim.csv` | The first ten NAC models, the mare models north of the equator (`secildi` 1: used), and checks of all 32 | `nac_sec.py`, `nac_denetle.py` |
| `nac_dikis.csv`, `arazi_puruzu.csv` | The seam in the map at the Nectaris rim site; relief of the simulated terrains | `nac_dikis.py`, `arazi_puruzu.py` |
| `nac_sinama.csv`, `nac_sinama_20km.csv` | NAC terrain with errors of synthetic images, first ten sites | `nac_sinama.py` |
| `uctan_uca.csv`, `uctan_uca_20km.csv`, `yukseklik_uctan.csv`, `yukseklik_uctan_20km.csv` | Joint test: errors from satellite images and terrain from NAC models; the last two hold the band | `nac_sinama.py`, `yukseklik_denemesi.py` |
| `cekim_sapmasi.csv`, `cekim_uctan_uca.csv`, `cekim_uctan_uca_20km.csv` | Deflection of the vertical, and the joint test with it | `cekim.py`, `nac_sinama.py` |
| `hata_*.csv` | Vehicle errors changed one at a time, and further errors added to them; `hata_serit_bilinen.csv` holds the first ten sites only | `hata_denemesi.py`, `hata_tani.py` |
| `*saglama.csv` | Checks without clouds, noise or errors | see DEVELOPMENT.md |

Files with `hata2` have the vehicle and map errors doubled.

## Columns

Angles are in degrees, longitudes east positive, on a sphere of radius 1737.4 km. A position counts as correct when `hata_m` is below 500.

| Column | Meaning |
|---|---|
| `tohum` | Random seed; the same seed gives the same place, drive and errors in related files |
| `yer`, `arazi`, `tur` | Site; terrain, `deniz` mare or `yayla` highland |
| `enlem`, `boylam` | Latitude and longitude |
| `uzunluk_km` | Length of the drive |
| `yontem` | Search: `serit` strip only, `genis` 300 km square only, `iki_asama` strip and then square, `yukseklik` band only. In `olasilik_*.csv`: `yukseklik` altitude, `donukluk` altitude and rotation, `yildiz` star camera, all as probabilities |
| `karar`, `ceza` | `olasilik_*.csv`: rule for the choice, `toplam` cost plus penalty (used in the article) or `log` with the logarithm of the cost; the penalty, −2 ln of the probability density |
| `alan` | Search area: `yildiz` star camera, `dunya_gunes` Earth and Sun, `dunya` strip, `yukseklik` band, `kare_N` square of N km |
| `alan_km2` | Size of the area |
| `hata_m` | Distance of the position found from the true one at the end of the drive; `inf` if the image gave a wholly wrong direction, so that the area lay elsewhere |
| `maliyet`, `gercek_maliyet` | Lowest cost of the fit; cost at the true place |
| `ikinci_fark` | Cost of the best place more than 500 m away, minus the lowest cost |
| `genisledi`, `secilen` | Whether the square was searched as well; the area whose result was chosen |
| `serit_icinde`, `icinde` | Whether the area contained the rover |
| `dunya_hatasi_km`, `gok_hatasi_km` | Error of the celestial fix alone |
| `sure_s` | Computing time on one core, seconds |
| `kaynak` | Drives: `nac` profile from the NAC model, `yapay` simulated map error. Images: `gercek` satellite image, `yapay` synthetic clouds, `bulutsuz` no clouds, `model` cloud-free model passed through the satellite geometry |
| `cekim` | Gravity: `duzeltmesiz` not corrected, `duzeltmeli` corrected |
| `hata`, `kat` | Vehicle error that was changed: `yol` distance, `yon` heading, `egim` tilt while driving, `gok` tilt while viewing Earth, `harita` map, `hepsi` all, `tekerlek` no visual odometry; and its multiple. For `yon_kayma` (heading drift), `yon_yuruyus` (random walk of the heading), `egim_iliski` and `yol_iliski` (tilt and distance error correlated over 500 m), `egim_sabit` (constant tilt error) and `yokus` (uphill slip per degree of slope) `kat` is the size itself |
| `kamera` | Width of Earth in the image: `genis` 30, `orta` 90, `dar` 390 pixels |
| `donme_hatasi_der` | Error of the rotation of the disk |
| `merkez_*` | Error of the centre of the disk, in arcseconds (`_ys`) or pixels (`_px`) |
| `hata_dunya_yonu_km`, `hata_yan_km` | Position error towards Earth and across |
| `dunya_yuksekligi`, `dunya_aydinligi`, `gorunen_aydinlik` | Altitude of Earth; lit fraction of the disk; lit fraction of the disk as seen by the satellite |
| `karo_disi` | Part of the strip that lay outside the map |
| `puruz_m`, `engebe_m` | Relief: standard deviation of the map elevation along 5 km after removal of a straight line |
| `profil_std_m`, `harita_farki_std_m` | Standard deviation of the elevations along the drive; of the map error along it |

## Reproducing the results

```
pip install -r requirements.txt
python -X utf8 kod/cozumle.py sonuclar/ilk_deneme.csv
python -X utf8 kod/uydu_cozumle.py sonuclar/uydu_sinama.csv
python -X utf8 kod/harita_hatasi.py
python -X utf8 kod/makale_tablolari.py
python -X utf8 kod/makale_sekilleri.py 3 4 7
python -X utf8 kod/sayilar.py
```

Run the commands from the main folder. They need only the files in this repository and no network access. `makale_tablolari.py` and `sayilar.py` rewrite the files in `tables` with identical values, `harita_hatasi.py` measures the map error again, and the figures are written to `figures`. A short test of the image matching is

```
python -X utf8 kod/calistir.py --kamera dar --n 16 --tohum 500 --bulutsuz --cikti figures/saglama.csv
```

which should agree with `sonuclar/saglama.csv` to rounding. The analyses were run with Python 3.13 on Windows; the figures use the Arial font.

For the full computation the raw data are needed:

| Data | Size | Place |
|---|---|---|
| [SLDEM2015 tile 30S-0, 0-45E](https://imbrium.mit.edu/DATA/SLDEM2015/TILES/FLOAT_IMG/SLDEM2015_512_30S_00S_000_045_FLOAT.IMG) | 1.4 GB | `veri` |
| [SLDEM2015 tile 0-30N, 0-45E](https://imbrium.mit.edu/DATA/SLDEM2015/TILES/FLOAT_IMG/SLDEM2015_512_00N_30N_000_045_FLOAT.IMG) | 1.4 GB | `veri` |
| 32 LROC NAC elevation models | 6.9 GB | `veri/nac`, with `kod/nac_indir.py`, and again with `--liste sonuclar/nac_adaylari_kuzey.csv` |
| 120 full-disk satellite images | 5.8 GB | `veri/uydu`, with `kod/uydu_indir.py` and then `kod/uydu_kucult.py` |
| [Gravity model GRGM660PRIM](https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/gggrx_0660pm_sha.tab) | 27 MB | `veri/grail`, then `python -X utf8 kod/cekim.py` |

`requirements-data.txt` lists the further packages for reading the raw files. The commands with their arguments and seeds stand at the top of each script. In this order: `calistir.py`; `uydu_sinama.py`, `uydu_cozumle.py --tablo`; `serit_calistir.py`; `alan_denemesi.py`; `nac_sinama.py`; `yukseklik_denemesi.py`; `yon_denemesi.py`; `olasilik_denemesi.py`; `hata_denemesi.py`, `hata_tani.py`; then the tables, figures and numbers. With 12 processes the strip test takes about 12 minutes and the area test about 20. The square of 100 km with an unknown heading takes about two hours with 6 processes.

## Words used in names and output

*adım* step, *alan* area, *araç* vehicle, *arama* search, *arazi* terrain, *bulut* cloud, *bulutsuz* cloud-free, *çekim* gravity, *çekül* vertical, *çözümle* analyse, *deneme* trial, *deniz* mare, *denetle* check, *dolun* nearly full, *dönüklük*, *dönme* rotation, *Dünya* Earth, *düzeltme* correction, *eğim* tilt or slope, *eğimölçer* tilt sensor, *engebe* relief, *evre* phase, *fark* difference, *geliştirme* development, *gerçek* real or true, *gök* sky, *Güneş* Sun, *harita* map, *hata* error, *hatasız* without errors, *iki aşama* two steps, *iki kat* doubled, *ince* thin or fine, *kaba* coarse, *kare* square, *kuşak* band, *küçült* reduce, *merkez* centre, *olağan* ordinary, *ortanca* median, *oturtma* fit, *profil* profile, *sağlama* check, *sapma* deflection, *sınama* test, *süre* duration, *şerit* strip, *tohum* seed, *uçtan uca* end to end (joint test), *uydu* satellite, *uyum* fit, *uzunluk* length, *yapay* synthetic, *yayla* highland, *yer* place, *yıldız* star, *yol* drive, *yön* direction, *yükseklik* elevation or altitude.

## Limits

The vehicle errors are assumptions; no rover data were used. All sites lie in two map tiles of the eastern near side. On maria the results depend strongly on how well the rover measures slope and distance. The satellites look at Earth from above the equator and from one ninth of the distance of the Moon. The 59 images at ordinary phases are too few to give the rate of rare gross errors. Where SLDEM2015 and the NAC model disagree by tens of metres, the search can choose a place far from the true one.

## Licence

Code: MIT ([LICENSE](LICENSE)). Data and documents: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md), which also lists the sources).
