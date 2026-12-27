# Licence for data and documents

The MIT License in `LICENSE` covers the scripts in `kod`.

Everything else (tables, results, lists and documents) is released under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0), © 2026 Ahmet Ertuğrul Arık.

Sources used in these files:

- **SLDEM2015** (Barker et al., 2016, https://doi.org/10.1016/j.icarus.2015.07.039), distributed by MIT and the Planetary Data System. All searches; windows of 4 km in `veri/harita_hatasi/pencere`, resampled to 20 m. The map itself is not included.
- **LROC NAC elevation models** (Henriksen et al., 2017, https://doi.org/10.1016/j.icarus.2016.05.012; NASA/GSFC/Arizona State University). Profiles at ten sites; windows of 4 km in `veri/harita_hatasi/nac`, resampled to 20 m. The models themselves are not included; `girdiler/nac_modelleri.csv` lists them.
- **GRGM660PRIM** gravity model (Lemoine et al., 2013, https://doi.org/10.1002/jgre.20118), from the PDS Geosciences Node. Not included.
- **GOES-16 and GOES-17** images (NOAA) and **Himawari-8** images (Japan Meteorological Agency), from the archives of the NOAA Open Data Dissemination programme. Only errors measured on them are included; `girdiler/uydu_goruntuleri.csv` lists the files.
- **Blue Marble Next Generation** (Stöckli et al., 2005, NASA Earth Observatory), as distributed with the package `basemap-data`. Not included.
- **DE421** ephemeris (Folkner et al., 2009, Jet Propulsion Laboratory), as distributed with the package `skyfield-data`. Not included.
