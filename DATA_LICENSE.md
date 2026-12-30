# Data Licensing and Attribution

This document describes the licensing, provenance, attribution, and redistribution conditions associated with the BA-PRPAD-CS reproducibility resources.

## 1. Original Source Code

The original source code and associated software documentation developed for BA-PRPAD-CS are licensed under the MIT License, as specified in the `LICENSE` file, to the extent that the project authors hold the corresponding licensing rights.

Third-party software, datasets, and data-derived materials remain subject to their respective licences and copyright notices.

## 2. Sen4AgriNet

Sen4AgriNet is used as the primary source of Sentinel-2 multispectral time-series observations and agricultural parcel information for NDVI analysis, spatial response diagnostics, and controlled anomaly screening experiments.

### Dataset Information

- Dataset: Sen4AgriNet (S4A)
- Study years: 2019 and 2020
- Sentinel-2 tiles: 31TCF, 31TCG, and 31TDG
- Official repository: https://github.com/Orion-AI-Lab/S4A
- Dataset repository: https://huggingface.co/datasets/orion-ai-lab/S4A
- Publication DOI: https://doi.org/10.1109/JSTARS.2022.3164771

### Licensing

The official Sen4AgriNet dataset card specifies the MIT License.

The underlying Land Parcel Identification System (LPIS) data for Catalonia and France are identified in the dataset documentation as being provided under the Open Data Commons Attribution License (ODC-By).

- Dataset licensing information: https://huggingface.co/datasets/orion-ai-lab/S4A/blob/main/README.md
- ODC-By licence: https://opendatacommons.org/licenses/by/1-0/

The original Sentinel-2 observations remain subject to the applicable Copernicus Sentinel data terms.

### Attribution

Sykas, D., Sdraka, M., Zografakis, D., and Papoutsis, I. (2022). A Sentinel-2 Multiyear, Multicountry Benchmark Dataset for Crop Classification and Segmentation With Deep Learning. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing.

DOI: 10.1109/JSTARS.2022.3164771.

## 3. AI4Boundaries

AI4Boundaries is used for agricultural parcel geometry characterization and boundary-related spatial analysis.

### Dataset Information

- Dataset: AI4Boundaries
- Provider: European Commission, Joint Research Centre (JRC)
- Dataset DOI: https://doi.org/10.2905/JRC.ENFKDWG
- Publication DOI: https://doi.org/10.5194/essd-15-317-2023

### Data Files

The following GeoPackage files are used:

- `ai4boundaries_parcels_vector_sampled.gpkg`
- `ai4boundaries_sampling.gpkg`

Official download directory:

https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/sampling/

### Licensing

The AI4Boundaries sampling dataset is licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence, according to the official copyright notice.

- Licence: https://creativecommons.org/licenses/by/4.0/
- Copyright notice: https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/sampling/copyright.txt

Reuse and adaptation require appropriate attribution and an indication of modifications.

### Attribution

Source: European Commission, Joint Research Centre (JRC), AI4Boundaries.

d'Andrimont et al. (2023). AI4Boundaries: an open AI-ready dataset to map field boundaries with Sentinel-2 and aerial photography. Earth System Science Data, 15, 317–329.

DOI: 10.5194/essd-15-317-2023.

The BA-PRPAD-CS study processes the original parcel geometries to derive geometric and boundary-related statistics. These derived analyses are produced by the study authors and do not represent official JRC products.

## 4. USDA BARC yield data and boundary proxies

The [USDA Beltsville Agricultural Research Center Gridded Yield Data Archive, version 1](https://doi.org/10.15482/USDA.ADC/28950746) supplies the yield data for the exploratory BARC analyses. USDA Ag Data Commons identifies the archive as U.S. Public Domain. Credit USDA Agricultural Research Service and the dataset authors. The [associated study](https://doi.org/10.1002/agg2.20474) describes the gridding procedure.

The [BARC boundary repository](https://github.com/AmeyGohil/hack-the-harvest) supplies `04_Evaluation/BARC_Corn.2021-2023.gpkg`. Its 2021–2023 field polygons serve as auxiliary proxies for the 2019 analysis. The original 2019 field boundaries remain unverified.

Obtain the [source file at the recorded commit](https://github.com/AmeyGohil/hack-the-harvest/blob/92c4ea9ed8fa95fa169456a74d6b4d08074e5525/04_Evaluation/BARC_Corn.2021-2023.gpkg) directly from the provider under its terms and verify the SHA-256 before use.

- Source commit `92c4ea9ed8fa95fa169456a74d6b4d08074e5525`
- SHA-256 `9647257991ab9466d578743bc407093232fab40606bc8c5d90113039a6a50c40`
- Git blob `037ca15671868b82cd2f36b5871767a0f667829b`

The [upstream citation instructions](https://github.com/AmeyGohil/hack-the-harvest#data-citation) identify Dulaney et al. and [Kraatz et al.](https://doi.org/10.3390/s23208595) and their associated datasets. Public access alone does not establish redistribution permission. The GeoPackage's redistribution terms require confirmation. Withhold the file and any materials requiring unresolved permissions from publication.

## 5. Copernicus Sentinel-2 Level-2A

Obtain observations from the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/). The [Sentinel data legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) allows open use subject to its conditions and requires source attribution on public communication or distribution. For original data use “Copernicus Sentinel data [Year]”. For modified observations use “Contains modified Copernicus Sentinel data [Year]”, substituting the acquisition year. For this study, credit the applicable years separately.

- Contains modified Copernicus Sentinel data 2019
- Contains modified Copernicus Sentinel data 2020

## 6. Derived materials and release review

The original software is covered by the [MIT licence](LICENSE). Derived statistical summaries, archived experiment scores, audit tables and prepared plotting data retain their respective source obligations. The plotting tables include reported BARC aggregates. The score archives include parcel identifiers and evaluation outputs. Confirm permissions and attribution for each class of material before redistribution. The original satellite imagery, full source datasets and third-party GeoPackage are obtained separately.

### Availability and permissions

- **Already public.** The main branch contains score tables, parcel identifiers, calibration observations, audit inputs and derived plotting data. Earlier commits also contain these materials. Public availability does not establish redistribution rights.
- **PRIVATE_ARCHIVED.** The original A03 archive, strict-score inputs, R4 server and replay JSON files and detailed new audit outputs are held locally. Release requires permission and privacy review.
- **NEEDS_PERMISSION_CONFIRMATION.** The BARC GeoPackage, parcel-level data, third-party derivatives and any new evidence packages require separate review. The MIT software licence grants no additional data rights.

The [IJDE guide](docs/IJDE_QUICKSTART.md) describes the available evaluation and figure workflows. The authors acknowledge the Sen4AgriNet developers, the European Commission Joint Research Centre, the parcel data providers, USDA and the Copernicus Sentinel programme.
