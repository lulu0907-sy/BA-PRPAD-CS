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

## 4. Derived Experimental Results

The Level 1 reproducibility archive contains selected archived experimental outputs, evaluation scores, statistical summaries, provenance manifests, and related verification resources.

These materials support the numerical verification of selected results reported in the associated manuscript.

The MIT License applicable to the original source code does not automatically extend to third-party data or data-derived materials.

Reuse and redistribution of derived experimental outputs must comply with the applicable source-data licences, attribution requirements, and any other relevant rights.

No additional blanket data licence is granted by this document.

## 5. Original Data Availability

The complete original Sen4AgriNet and AI4Boundaries datasets are not redistributed through this source-code repository.

Users should obtain the original data directly from the official sources listed above.

Large intermediate datasets and raw satellite imagery are not included in the Level 1 reproduction archive.

## 6. Reproduction Scope

The Level 1 resources support verification of selected numerical results from archived experimental outputs.

They do not constitute complete end-to-end reproduction from raw satellite imagery and parcel geometries.

For detailed reproduction instructions, archived source mappings, and known limitations, refer to:

- `README.md`
- `docs/REPRODUCTION.md`
- `docs/LEVEL1.md`
- `docs/FIGURE_MAPPING.md`

## 7. Acknowledgements

The authors acknowledge the Sen4AgriNet dataset developers, the European Commission Joint Research Centre, the original agricultural parcel data providers, and the Copernicus Sentinel programme for making the underlying research data available.
