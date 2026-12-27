# Settings, tests and later additions

This file states which data were used to choose the settings, which were kept for the tests, and what was added after results were known. The study was carried out on 27 December 2026. Nothing was registered in advance with an outside body, and no limits for success were set beforehand.

## Development and test data

Every trial is defined by its random seed, so the separation can be checked in the `tohum` column of the result files. A dash means that the settings of the rows above were used unchanged.

| Step | Used to choose settings | Used for the results |
|---|---|---|
| Rotation and centre of the disk, synthetic images | seeds 1000-1159 | 20000-20299 |
| Same, satellite images | first 12 images of each satellite | the other 28 of each satellite |
| Strip search, simulated drives | 1000-1059 in each terrain | 50000-50199 (doubled errors: 50000-50099) |
| Two-step search, simulated drives | same, for the limit of the fit (`UYUM_SINIRI` in `kod/serit.py`) | 60000-60199 (60000-60099) |
| Search area, simulated drives | - | 70000-70199 (70000-70099) |
| NAC terrain, errors of synthetic images | - | 90000-90029, 20 km drives 95000-95019 |
| Joint test | - | 120000-120029, 20 km drives 125000-125019 |

The image matching was not changed for the satellite images. One property of the satellites was noticed on the development images and then modelled: they scan Earth from north to south in about 9.5 minutes, which tilts the boundary between day and night by about 1°. The model used for comparison computes the position of the Sun for the scan time of each row.

The probability with which the strip should contain the rover (95%) and the preference for the strip in the two-step search follow from the design and were not fitted.

## Added after results were known

- **Two-step search.** The strip test had shown that the strip misses the rover in 6-8% of the simulated drives and that this limits long drives. The two-step search was then built and tested on new seeds.
- **Gravity and vehicle errors.** The joint test was repeated on the same drives with the deflection of the vertical and with changed vehicle errors. The search was not changed.
- **Band.** The study first set out to use the rotation of the disk. The search with the altitude of Earth alone was added after the joint test, on the same drives and with the same random numbers, to measure what the rotation contributes. It contributes little, and this became a main result.
- **Errors correlated along the track.** Added together with the band, on the drives of the joint test.
- **Recognising failures.** That most wrong positions also exceed the limit of the fit was noticed after the joint test. It has not been tested on other drives.

## Checks

| Check | Result | File |
|---|---|---|
| Image matching without clouds and noise, 390 pixels, 16 trials | median position error 0.1 km; one error of thousands of km with a fully lit disk, where the boundary between day and night is missing | `saglama.csv` |
| Cloud-free images in the views of the satellites, ordinary phases | median rotation error 0.01° at 390 and 0.03° at 90 pixels | `uydu_saglama.csv` |
| Coastlines of the satellite images against the map | agreement to 1-2 km, rotation at most 0.02° | `uydu_oturma.csv` |
| Drives without any error, simulated terrain, 5 km and longer | error 0 m in all 48 cases of each search | `serit_saglama.csv` |
| Same, areas of different size | error 0 m in the four squares; in the areas from the sky whenever they contained the rover | `alan_saglama.csv` |
| Same, on the drives of the ten sites | error 0 m with the square and the two-step search | `nac_saglama.csv` |
| Deflection of the vertical against a point mass | relative difference 5e-9 | `python kod/cekim.py --sina` |

In drives of 1-2 km the coarse search can miss the true place even without errors, because many places fit almost equally well.

## Known weak points

The search does not know the size of its own errors. When the distance error is much larger than assumed, the limit of the fit is exceeded often and the square is searched more often than needed, and the coarse search, which does not scan the scale of the distance, can miss the true place in long drives (`hata_tani.csv`).

The settings for the gravity correction (degree 420, crustal density 2550 kg m⁻³) were chosen from the agreement of the gravity model with the terrain and from the literature, not from the position errors.
