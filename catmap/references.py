"""Références scientifiques des méthodes, affichées dans les infobulles (format auteurs, année, titre, revue ou éditeur, DOI si connu).

Seules des références dont les éléments sont connus avec certitude sont citées ; pour les jeux de données sans article de référence stable,
le producteur et l'identifiant du jeu sont donnés. À faire relire avant tout usage dans une publication."""

REFS = {
    "beaufort": ["Met Office. *Beaufort wind force scale* (force 8 « gale » dès 17 m/s ; force 10 « storm » dès 25 m/s ; force 11 « violent storm » dès 29 m/s ; "
                 "force 12 « hurricane » dès 33 m/s). https://metoffice.gov.uk/guide/weather/marine/beaufort-scale"],
    "nccs_hail": ["NCCS (Suisse). *Hail Climate Switzerland – Return periods* : tous les 50 ans, des grêlons d'au moins 3 cm sur une toiture de référence de 100 m² ; tous les "
                  "20 ans, 5 à 6 cm par km² (± 0,5 à 1 cm). https://www.nccs.admin.ch/nccs/en/home/the-nccs/priority-themes/hail-climate-switzerland/return-periods.html"],
    "ehrensperger_hail": ["Ehrensperger, G., Meyer, V. K., Falkensteiner, M.-A., & Hell, T. *From Radar to Risk: Building a High-Resolution Hail Database for Austria and "
                          "Estimating Risk Through the Integration of Distributional Neural Networks into the Metastatistical Framework.* arXiv:2507.06429 (niveaux de retour "
                          "des grêlons de 3, 4 et 5 cm)."],
    "thinkhazard": ["GFDRR. *ThinkHazard! – Hazard classification* (classes très faible, faible, moyen, élevé selon des périodes de retour et des seuils d'intensité par aléa). "
                    "https://gfdrr.github.io/thinkhazard/hazard-classification"],
    "climada": ["Aznar-Siguan, G., & Bresch, D. N. (2019). CLIMADA v1: a global weather and climate risk assessment platform. *Geoscientific Model "
                "Development*, 12, 3085. https://gmd.copernicus.org/articles/12/3085/2019/"],
    "ccr_rga": ["SDES (Ministère de la Transition écologique). *Chiffres clés des risques naturels, fiche 23 : retrait-gonflement des argiles* "
                "(coût moyen par sinistre d'environ 21 000 € par maison en France, 1990-2015, source CCR ; coût assuré cumulé 1995-2019 d'un peu plus de 12 Md€ de 2023)."],
    "gev": ["Hosking, J. R. M. (1990). L-moments: analysis and estimation of distributions using linear combinations of order statistics. "
            "*Journal of the Royal Statistical Society, Series B*, 52(2), 105–124.",
            "Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer, London."],
    "gpd": ["Pickands, J. (1975). Statistical inference using extreme order statistics. *The Annals of Statistics*, 3(1), 119–131.",
            "Davison, A. C., & Smith, R. L. (1990). Models for exceedances over high thresholds. *Journal of the Royal Statistical Society, Series B*, "
            "52(3), 393–442.",
            "Hosking, J. R. M. (1990), op. cit. (estimation par moments L)."],
    "era5": ["Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999–2049. "
             "doi:10.1002/qj.3803."],
    "era5land": ["Muñoz-Sabater, J., et al. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science "
                 "Data*, 13, 4349–4383. doi:10.5194/essd-13-4349-2021 (maille de 0,1°, terres émergées, 1950 à aujourd'hui).",
                 "Jeu de données Earth Engine : ECMWF/ERA5_LAND/HOURLY, bande total_precipitation_hourly (m)."],
    "tracks": ["Hodges, K. I. (1994). A general method for tracking analysis and its application to meteorological data. *Monthly Weather Review*, "
               "122(11), 2573–2586.",
               "Ullrich, P. A., et al. (2021). TempestExtremes v2.1: a community framework for feature detection, tracking, and analysis in large "
               "datasets. *Geoscientific Model Development*, 14, 5023–5048.",
               "Roberts, J. F., et al. (2014). The XWS open access catalogue of extreme European windstorms from 1979 to 2012. "
               "*Natural Hazards and Earth System Sciences*, 14, 2487–2501.",
               "Jeu de données : Copernicus Climate Change Service (C3S), « European windstorm reanalysis: tracks and footprints » "
               "(sis-european-wind-storm-reanalysis)."],
    "emanuel": ["Emanuel, K. (2011). Global warming effects on U.S. hurricane damage. *Weather, Climate, and Society*, 3(4), 261–268."],
    "jrc_flood": ["Baugh, C., et al. (2024). Global river flood hazard maps (GloFAS, v2.1.2). European Commission, Joint Research Centre (JRC Data "
                  "Catalogue)."],
    "schmid_hail": ["Schmid, T., Portmann, R., Villiger, L., Schröer, K., & Bresch, D. N. (2024). An open-source radar-based hail damage model for "
                    "buildings and cars. *Natural Hazards and Earth System Sciences*, 24, 847-872. doi:10.5194/nhess-24-847-2024 (Table 2 ; forme "
                    "sigmoïdale d'après Emanuel, K. (2011), *Weather, Climate, and Society*, 3, 261-268).",
                    "Approche simplifiée par CatMap : taux de dommage moyen évalué à 50 mm × fréquence annuelle des événements ≥ 5 cm (Battaglioli "
                    "et al., 2025)."],
    "aqueduct": ["Ward, P. J., et al. (2020). *Aqueduct Floods Methodology*. Technical Note, World Resources Institute.",
                 "Muis, S., Verlaan, M., Winsemius, H. C., Aerts, J. C. J. H., & Ward, P. J. (2016). A global reanalysis of storm surges and extreme "
                 "sea levels. *Nature Communications*, 7, 11969.",
                 "Gorelick, N., et al. (2017). Google Earth Engine: planetary-scale geospatial analysis for everyone. *Remote Sensing of "
                 "Environment*, 202, 18-27."],
    "jrc_damage": ["Huizinga, J., de Moel, H., & Szewczyk, W. (2017). *Global flood depth-damage functions: methodology and the database with "
                   "guidelines*. EUR 28552 EN, Publications Office of the European Union, JRC105688. doi:10.2760/16510."],
    "hazus": ["FEMA. *Hazus Inland Flood Model Technical Manual*. Federal Emergency Management Agency, Washington, D.C. "
              "(fonctions profondeur-dommage utilisées : jeu publié sur Zenodo, enregistrement 10027236)."],
    "hazus_eq": ["FEMA. *Hazus Earthquake Model Technical Manual* (Hazus 6.1). Federal Emergency Management Agency, Washington, D.C. : courbes de fragilité "
                 "lognormales par état de dommage (chapitre 5) ; § 5.4.3 et tableaux 5-37 à 5-40 : fragilité structurelle en PGA équivalente "
                 "(β = 0,64) ; pertes économiques : chapitre 11."],
    "gem": ["Pagani, M., et al. (2020). The 2018 version of the Global Earthquake Model: hazard component. *Earthquake Spectra*, 36(1_suppl), 226–251.",
            "GEM Foundation (2023). Global Seismic Hazard Map, version 2023.1. Zenodo, doi:10.5281/zenodo.8409647."],
    "eshm20": ["Danciu, L., et al. (2021). *The 2020 update of the European Seismic Hazard Model: model overview*. EFEHR Technical Report 001, "
               "v1.0.0. doi:10.12686/a15."],
    "grele": ["Battaglioli, F., Taszarek, M., Groenemeijer, P., Púčik, T., & Rädler, A. T. (2025). Contrasting trends in very large hail events and "
              "related economic losses across the globe. *Nature Geoscience*. doi:10.1038/s41561-025-01868-0.",
              "Jeu de données : ESSL, « Contrasting trends in very large hail events… » (grêle ≥ 5 cm, ERA5, 0,25°, 1950–2023), Zenodo, "
              "doi:10.5281/zenodo.17379738 (licence CC BY-NC-ND 4.0). Données de reproduction de l'article : doi:10.5281/zenodo.17064885.",
              "Modèle de l'article : régression logistique AR-CHaMo appliquée à ERA5 (probabilité d'éclair × probabilité conditionnelle de grêle ≥ 5 cm, "
              "pas de 3 h)."],
    "weibull": ["Makkonen, L. (2006). Plotting positions in extreme value analysis. *Journal of Applied Meteorology and Climatology*, 45(2), 334–340 "
                "(positions de Weibull i/(n+1) utilisées pour le quantile empirique)."],
    "irip": ["Breil, P., Lagadec, L.-R., & González-Sosa, E. (2016). *Inondation pluviale et développement périurbain*. NOVATECH 2016 "
             "(méthode IRIP : trois cartes production, transfert, accumulation ; facteurs notés 0 ou 1).",
             "Dehotin, J., & Breil, P. (2011). Note technique de la méthode IRIP (Indicateur de Ruissellement Intense Pluvial), Irstea / INRAE "
             "(note citée par les publications de la méthode ; non consultée par CatMap).",
             "DRIEAT Île-de-France. *Guide méthodologique ruissellement* (2023) : description de l'IRIP (cartes qualitatives, sans débit ni hauteur d'eau)."],
    "irip_braud": ["Braud, I., et al. (2020). A method to use proxy data of runoff-related impacts for the evaluation of a model mapping intense storm "
                   "runoff hazard: application to the railway context. *Natural Hazards and Earth System Sciences*, 20, 947–962 (application de l'IRIP : "
                   "seuils de pente et d'indice topographique calculés par zone d'étude par classification en 2 classes ; aire drainée 2,5 ha ; Ks < 1e-6 m/s)."],
    "gally": ["Gally, T. (2018). *Validation du modèle de ruissellement intense (IRIP)*. Mémoire de M2 Hydroressources, Université Grenoble Alpes. "
              "hal-03787493 (cité par le porteur du projet comme source du seuil d'aire drainée ; non consulté par CatMap)."],
    "barjot": ["Barjot, G., Breil, P., & Braud, I. (2023). Substitution des indicateurs topographiques par une approche à l'aide de géomorphons dans la "
               "méthodologie IRIP. *NOVATECH 2023*, Lyon. hal-04176937 (score de géomorphons de 0 à 3)."],
    "geomorphons": ["Jasiewicz, J., & Stepinski, T. F. (2013). Geomorphons, a pattern recognition approach to classification and mapping of landforms. "
                    "*Geomorphology*, 182, 147–156 (référence citée dans Barjot et al., 2023 ; Stepinski & Jasiewicz, 2011, également citée par ces auteurs)."],
    "amatulli": ["Amatulli, G., et al. (2020). Geomorpho90m, empirical evaluation and accuracy assessment of global high-resolution geomorphometric "
                 "layers. *Scientific Data*, 7, 162."],
    "hihydrosoil": ["Simons, G. W. H., Koster, R., & Droogers, P. (2020). *HiHydroSoil v2.0: high resolution soil maps of global hydraulic properties*. "
                    "FutureWater Report 213 (groupe hydrologique de sol, conductivité hydraulique à saturation ; 250 m)."],
    "hydrobasins": ["Lehner, B., & Grill, G. (2013). Global river hydrography and network routing: baseline data and new approaches to study the world's "
                    "large river systems. *Hydrological Processes*, 27(15), 2171–2186 (HydroSHEDS / HydroBASINS, niveaux 1 à 12)."],
    "zt1987": ["Zevenbergen, L. W., & Thorne, C. R. (1987). Quantitative analysis of land surface topography. *Earth Surface Processes and Landforms*, "
               "12, 47–56 (courbure du profil ; rupture de pente)."],
    "rubin": ["Rubin, J. M. (1967). Optimal classification into groups: an approach for solving the taxonomy problem. *Journal of Theoretical Biology*, "
              "15, 103–144 (classification optimale en 2 classes)."],
    "twi": ["Beven, K. J., & Kirkby, M. J. (1979). A physically based, variable contributing area model of basin hydrology. *Hydrological Sciences "
            "Bulletin*, 24(1), 43–69 (indice topographique ln(a / tan β))."],
    "merit": ["Yamazaki, D., et al. (2019). MERIT Hydro: a high-resolution global hydrography map based on latest topography datasets. *Water Resources "
              "Research*, 55, 5053–5073 (altitude et aire drainée amont, 90 m)."],
    "gem15": ["Batchu, V. V., et al. (2026). *GEM-15 : modèles mondiaux d'élévation de surface et de terrain à 15 m à partir d'imagerie stéréo optique submétrique*. EarthArXiv, doi:10.31223/X55N75 (CC BY 4.0)."],
    "meta_canopy": ["Tolan, J., et al. (2024). Very high resolution canopy height maps from RGB imagery using self-supervised vision transformer and convolutional decoder trained on aerial lidar. *Remote Sensing of Environment*, 300, 113888."],
    "ibtracs": ["Knapp, K. R., Kruk, M. C., Levinson, D. H., Diamond, H. J., & Neumann, C. J. (2010). The International Best Track Archive for Climate Stewardship (IBTrACS). *Bulletin of the "
                "American Meteorological Society*, 91(3), 363–376. Version v04r01 : NOAA National Centers for Environmental Information."],
    "worldcover": ["Zanaga, D., et al. (2022). *ESA WorldCover 10 m 2021 v200*. doi:10.5281/zenodo.7254221 (CC BY 4.0)."],
    "gcn250": ["Jaafar, H. H., Ahmad, F. A., & El Beyrouthy, N. (2019). GCN250, new global gridded curve numbers for hydrologic modeling and design. "
               "*Scientific Data*, 6, 145 (numéros de courbe SCS à 250 m ; licence CC BY 4.0)."],
    "ar6_spm": ["IPCC (2021). *Climate Change 2021: The Physical Science Basis. Contribution of Working Group I to the Sixth Assessment Report*, Summary for "
                "Policymakers (SPM). Cambridge University Press. Tableau SPM.1 (réchauffement mondial 2021-2040, 2041-2060, 2081-2100 par rapport à 1850-1900, "
                "scénarios SSP1-2.6, SSP2-4.5, SSP5-8.5) ; B.2.4 (précipitations quotidiennes extrêmes : environ +7 % par °C de réchauffement, confiance élevée). "
                "Les équivalences SSP ≈ RCP ne sont qu'approximatives. Réchauffement observé : 0,85 °C pour 1995-2014 (estimation centrale, IPCC AR6 WG1, Résumé technique, encadré transversal 1) et 1,09 °C "
                "pour 2011-2020 (valeur attribuée à l'IPCC AR6 WG1 par un article de Carbon Brief ; rapport non relu directement)."],
    "aqueduct_flood": ["WRI. *Aqueduct Floods* v2 (cartes de profondeur d'inondation fluviale et côtière, 1 km, historique, RCP4.5 et RCP8.5, horizons 2030, 2050, 2080 ; "
                       "percentiles 5, 50 et 95 de l'élévation du niveau de la mer ; option subsidence). Collection Earth Engine `WRI/Aqueduct_Flood_Hazard_Maps/V2`. "
                       "Pas de scénario RCP2.6 : le scénario faible de CatMap est une interpolation par le réchauffement (hypothèse CatMap)."],
    "severino_wind": ["Severino, L., et al. (2024). *Natural Hazards and Earth System Sciences*, 24, 1555–1578 (dommages des tempêtes hivernales européennes, 30 modèles CMIP6, "
                      "CLIMADA, 2070-2100 contre 1980-2010) : le sens du changement varie selon les régions et la dispersion entre modèles domine ; "
                      "ce sont des changements de dommages, pas de vitesse de vent."],
    "severino_data": ["Severino, L., et al. (2024). Jeu de données et scripts de l'étude sur les tempêtes hivernales européennes (aléas CLIMADA par modèle CMIP6, historique et "
                      "SSP1-2.6 à SSP5-8.5), Zenodo, doi 10.5281/zenodo.11058585 (données) et 10.5281/zenodo.11048701 (scripts), licence CC-BY 4.0. "
                      "CatMap en tire des facteurs de niveau de retour par modèle (méthode CatMap, non publiée par les auteurs)."],
    "cmip6_cds": ["Eyring, V., et al. (2016). Overview of the Coupled Model Intercomparison Project Phase 6 (CMIP6) experimental design and organization. *Geoscientific Model "
                  "Development*, 9, 1937–1958. Données : Copernicus Climate Change Service, « CMIP6 climate projections » (jeu `projections-cmip6`), Climate Data Store. "
                  "Scénarios SSP : O'Neill, B., et al. (2016), *Geoscientific Model Development*, 9, 3461–3482. Références citées de mémoire (références complètes non reconsultées ici)."],
    "cordex_cds": ["Jacob, D., et al. (2014). EURO-CORDEX: new high-resolution climate change projections for European impact research. *Regional Environmental Change*, 14, 563–578. "
                   "Données : Copernicus Climate Change Service, « CORDEX regional climate model data on single levels » (jeu `projections-cordex-domains-single-levels`), Climate Data Store. "
                   "Référence citée de mémoire (article non reconsulté ici)."],
    "knutson_tc": ["Knutson, T., et al. (2020). Tropical cyclones and climate change assessment, Part II: Projected response to anthropogenic warming. *Bulletin of the "
                   "American Meteorological Society*, 101(3) (à +2 °C : part des cyclones de catégories 4-5 en hausse, vent maximal en hausse d'environ 5 %, "
                   "précipitations en hausse d'environ 14 % ; fréquence incertaine). Résumé consulté, article complet non consulté."],
    "gee": ["Gorelick, N., et al. (2017). Google Earth Engine: planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, "
            "202, 18-27."],
    "scscn": ["USDA-NRCS. *National Engineering Handbook, Part 630 Hydrology*, chapitre 10 (Estimation of direct runoff from storm rainfall : méthode du "
              "numéro de courbe) et chapitre 16 (Hydrographs : hydrogramme unitaire triangulaire, débit de pointe)."],
    "kirpich": ["Kirpich, Z. P. (1940). Time of concentration of small agricultural watersheds. *Civil Engineering*, 10(6), 362.",
                "Hack, J. T. (1957). *Studies of longitudinal stream profiles in Virginia and Maryland*. U.S. Geological Survey Professional Paper 294-B "
                "(longueur du cours d'eau L = 1,4 A^0,6)."],
    "manning": ["Chow, V. T. (1959). *Open-Channel Hydraulics*. McGraw-Hill, New York (formule de Manning ; coefficients de rugosité)."],
    "andreadis": ["Andreadis, K. M., Schumann, G. J.-P., & Pavelsky, T. (2013). A simple global river bankfull width and depth database. *Water Resources "
                  "Research*, 49, 7164–7168 (largeur w = 7,2 Q^0,5 et profondeur d = 0,27 Q^0,3 de plein bord ; Q = débit de pointe annuel moyen ≈ période de "
                  "retour 2 ans ; MAE de largeur de 25 à 62 % selon les fleuves, meilleure pour les chenaux uniques).",
                  "Moody, J. A., & Troutman, B. M. (2002). Characterization of the spatial variability of channel morphology. *Earth Surface Processes and "
                  "Landforms*, 27, 1251–1266 (relations puissance largeur-débit et profondeur-débit citées par Andreadis et al. ; référence non consultée "
                  "par CatMap, à vérifier)."],
    "hand": ["Nobre, A. D., et al. (2011). Height Above the Nearest Drainage, a hydrologically relevant new terrain model. *Journal of Hydrology*, 404, "
             "13–29.",
             "Donchyts, G., et al. (2016). Global 30 m height above the nearest drainage. *EGU General Assembly 2016* (jeu communautaire Earth Engine "
             "users/gena/GlobalHAND, CC BY 4.0 ; bande et unité non documentées)."],
    "tr55": ["USDA-NRCS (1986). *Urban Hydrology for Small Watersheds*, Technical Release 55 (TR-55), tableau 3-1 : coefficients de Manning pour l'écoulement en nappe "
             "(ordres de grandeur repris par CatMap par classe d'occupation du sol, à relire)."],
    "gsw": ["Pekel, J.-F., Cottam, A., Gorelick, N., & Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. "
            "*Nature*, 540, 418–422 (jeu Earth Engine JRC/GSW1_4, bande occurrence)."],
    "sswi": ["Vidal, J.-P., Martin, E., Franchistéguy, L., Habets, F., Soubeyroux, J.-M., Blanchard, M., & Baillon, M. (2010). Multilevel and multiscale drought "
             "reanalysis over France with the Safran-Isba-Modcou hydrometeorological suite. *Hydrology and Earth System Sciences*, 14, 459–478. "
             "doi:10.5194/hess-14-459-2010 (SWI = (w − w_flétrissement) / (w_capacité au champ − w_flétrissement) ; SSWI : standardisation par mois "
             "calendaire et échelle de 1 à 24 mois, estimation de densité par noyau ; seuils −0,84 (20 %) et −1,64 (5 %)).",
             "McKee, T. B., Doesken, N. J., & Kleist, J. (1993). The relationship of drought frequency and duration to time scales. *8th Conference on "
             "Applied Climatology*, AMS, 179–184 (classes de sécheresse : 0 à −0,99 légère, −1 à −1,49 modérée, −1,5 à −1,99 sévère, ≤ −2 extrême ; "
             "citée par Vidal et al., 2010)."],
    "catnat_sech": ["Météo-France. *Rapport météorologique CatNat sécheresse* (éditions 2018 et 2024 ; note CatNat 2023) : critère fondé sur le SWI uniforme moyenné sur "
                    "3 mois et classé sur 50 ans (période de retour d'au moins 25 ans), évolué en 2024 (minimum annuel des moyennes mensuelles, 30 ans). "
                    "Lu dans les documents publiés, sans reproduction des seuils exacts."],
    "barthelemy": ["Barthelemy, S., et al. (2024). A new approach for drought index adjustment to clay-shrinkage-induced subsidence over France: advantages of the "
                   "interactive leaf area index. *Natural Hazards and Earth System Sciences*, 24, 999–1016 (indice annuel de « magnitude » à partir du SWI "
                   "journalier ; meilleure corrélation de Kendall avec les sinistres CCR sur la couche profonde 0,8–1,0 m ; l'article n'analyse pas la pente "
                   "ni les arbres)."],
    "corti": ["Corti, T., Wüest, M., Bresch, D., & Seneviratne, S. I. (2011). Drought-induced building damages from simulations at regional scale. *Natural Hazards "
              "and Earth System Sciences*, 11, 3335–3342 (indicateur de mouvement vertical du sol de retrait-gonflement ; vulnérabilité fonction de l'argile et "
              "de l'occupation du sol ; calibrage sur des sinistres d'assureurs)."],
    "charpentier": ["Charpentier, A., James, M., & Ali, H. (2021). Predicting drought and subsidence risks in France. arXiv:2107.07668 (sinistres d'assureurs ; "
                    "SSWI, SPI et indice de température du sol calculés sur ERA5-Land à 9 km ; argile de la couche superficielle ; pente et arbres cités "
                    "comme informations manquantes)."],
    "dgaln": ["MEDD / DGALN (2004). *Sécheresse et construction : comment prévenir les désordres dans l'habitat individuel* (plaquette). Règles de plantation : "
              "distance au bâtiment d'au moins 1 H pour un arbre isolé et 1,5 H pour une haie (H = hauteur adulte), sauf écran antiracines de 2 m ; "
              "sur terrain en pente, fondations plus profondes côté aval."],
    "openlandmap": ["OpenLandMap : teneur en argile (% kg/kg) à 250 m, profondeurs standard 0, 10, 30, 60, 100 et 200 cm (v02), licence CC-BY-SA 4.0 ; jeu Earth "
                    "Engine OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02."],
    "soilgrids": ["Poggio, L., et al. (2021). SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. *SOIL*, 7, 217–240. "
                  "doi:10.5194/soil-7-217-2021 (argile en g/kg, 250 m, licence CC BY 4.0 ; jeu Earth Engine projects/soilgrids-isric/clay_mean)."],
    "glo30": ["Copernicus DEM GLO-30 (ESA / Airbus) : modèle numérique de surface mondial à 30 m (jeu Earth Engine COPERNICUS/DEM/GLO30) ; contient la canopée et le bâti."],
    "usda_texture": ["Soil Survey Division Staff (1993). *Soil Survey Manual*, USDA Handbook 18 (triangle des textures : sablo-argileux ≥ 20 % d'argile, argilo-limoneux ≥ 27 %, "
                     "argileux ≥ 40 %), repères utilisés par CatMap pour les classes d'argile avant calibrage."],
    "aal": ["Principe de la perte annuelle moyenne : intégration de la perte par rapport à la probabilité annuelle de dépassement "
            "(méthode des trapèzes entre les périodes de retour retenues, sans extrapolation) ; voir par exemple Grossi, P., & Kunreuther, H. (2005), "
            "*Catastrophe Modeling: A New Approach to Managing Risk*, Springer."],
}


def refs_md(*keys: str, title: str = "Références") -> str:
    """Bloc Markdown « Références » pour une infobulle (une ligne par référence, sans doublon)."""
    seen, lines = set(), []
    for k in keys:
        for r in REFS.get(k, []):
            if r not in seen:
                seen.add(r)
                lines.append("• " + r)
    return f"**{title}**\n\n" + "\n\n".join(lines) if lines else ""


# Citations seules (sans résumé du contenu), regroupées par thème dans les infobulles de l'onglet Sécheresse.
CITES = {
    "ordinal": ["McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal Statistical Society B*, 42(2), 109–142."],
    "kappa": ["Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics*, 33(1), 159–174."],
    "spatialcv": ["Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), "
                  "913–929. doi:10.1111/ecog.02881."],
    "era5land": ["Muñoz-Sabater, J., et al. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data*, 13, "
                 "4349–4383. doi:10.5194/essd-13-4349-2021."],
    "sswi": ["Vidal, J.-P., et al. (2010). Multilevel and multiscale drought reanalysis over France with the Safran-Isba-Modcou hydrometeorological suite. "
             "*Hydrology and Earth System Sciences*, 14, 459–478. doi:10.5194/hess-14-459-2010.",
             "McKee, T. B., Doesken, N. J., & Kleist, J. (1993). The relationship of drought frequency and duration to time scales. *8th Conference on Applied "
             "Climatology*, AMS, 179–184."],
    "sech_usage": ["Charpentier, A., James, M., & Ali, H. (2021). Predicting drought and subsidence risks in France. arXiv:2107.07668.",
                   "Barthelemy, S., et al. (2024). A new approach for drought index adjustment to clay-shrinkage-induced subsidence over France: advantages of the "
                   "interactive leaf area index. *Natural Hazards and Earth System Sciences*, 24, 999–1016."],
    "catnat": ["Météo-France. *Rapport météorologique CatNat sécheresse* (éditions 2018 et 2024)."],
    "corti": ["Corti, T., Wüest, M., Bresch, D., & Seneviratne, S. I. (2011). Drought-induced building damages from simulations at regional scale. *Natural Hazards "
              "and Earth System Sciences*, 11, 3335–3342."],
    "gev": REFS["gev"],
    "openlandmap": ["OpenLandMap, teneur en argile (% kg/kg), v02, jeu Earth Engine OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02."],
    "soilgrids": ["Poggio, L., et al. (2021). SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. *SOIL*, 7, 217–240. "
                  "doi:10.5194/soil-7-217-2021."],
    "usda": ["Soil Survey Division Staff (1993). *Soil Survey Manual*, USDA Handbook 18."],
    "dgaln": ["MEDD / DGALN (2004). *Sécheresse et construction : comment prévenir les désordres dans l'habitat individuel* (plaquette)."],
    "worldcover": REFS["worldcover"],
    "gem15": REFS["gem15"],
    "meta_canopy": REFS["meta_canopy"],
    "glo30": ["Copernicus DEM GLO-30 (ESA / Airbus), jeu Earth Engine COPERNICUS/DEM/GLO30."],
}


def refs_themes(*groups, title: str = "Références") -> str:
    """Bloc de références par thème : ``refs_themes(("SWI", ["sswi"]), ("Argile", ["soilgrids"]))`` ; une citation par ligne, sans commentaire."""
    parts = []
    for name, keys in groups:
        seen, lines = set(), []
        for k in keys:
            for r in (CITES.get(k) or REFS.get(k, [])):
                if r not in seen:
                    seen.add(r)
                    lines.append("• " + r)
        if lines:
            parts.append(f"*{name}*\n\n" + "\n\n".join(lines))
    return f"**{title}**\n\n" + "\n\n".join(parts) if parts else ""
