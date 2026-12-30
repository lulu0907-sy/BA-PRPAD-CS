# IJDE A01–A04 final targeted sensitivity evidence

A01, A02, A03 and A04 completed. A03 server score archive SHA256: d0e02aea3d488e5dc254cd296af0bf44e32c85a069a501e066145bc2edded4df.

## Validation
- Original F02 HOLD pAUC 630 rows replayed before A01/A02/A04.
- A03 input manifest 1097 entries: 1096 exact path+hash matches; one relocated helper identical SHA256.
- Known exclusions 97 identities (96 original calibration, 1 additional known DEV copy); 110 pre-crop-filter rows removed including 13 conservative ID-related proxies. Candidate rows 130935→130825. 9721 crop/date fit status records; 8756 successful (8761 before), 5 lost successful fit statuses; 2272 sample counts changed, no count increased. 3787 finite training observations removed across model groups.
- All 13665 clean and 11520 event keys preserved; all non-IF method scores and common-valid flags identical. IF score changes 6211 clean, 1535 event. 95 calibration cases / 3027 slots; 191 HOLD clean controls / 7192 slots. HOLD membership 574 (191 core, 191 clean, 192 boundary), common-five core subset 112.
- A03 independent evaluation: all nine returned CSV files and status reproduced (CSV byte-for-byte identical); 10000 replicates.
- A02 vs A03: all five non-IF methods unchanged, IForestTime all-cases pAUC 0.597894→0.597946, common-five 0.469295→0.469136.
- A03 common-five: CS 0.408097 vs BA 0.375517, difference +0.032580, unadjusted paired 95% CI [0.009964, 0.056901]; IForestTime 0.469136; CS not universally superior. Positive CS–BA mean in 5/6 year-tile units.
- A04: no-edge subset 112173 records, legacy boundary rates MeanSTD 30.5537%, MedianMAD 38.1937%, BA-PRPAD 10.8295%. Boundary weight 1.0→1.5 decreases boundary response 19.5824%→10.8295% while core unchanged; absolute macro BBI decline 4.6177 pp. A04 screening: original thresholds, known-de-duplicated no-edge HOLD 483; not joint A03+A04 protocol.
- See individual output rows for exact numeric values; above rounded.

## Interpretation and caveats
A03 is the corrected targeted HOLD sensitivity, not global physical-parcel disjointness certification. Only IForest refitted; other reference pools unchanged; known repeated HOLD entries removed, 95 original calibration controls retained without substitutions. Conservative exclusions may remove legitimate same-ID records. Full original vector polygons not retrieved; overlap confirmed on georeferenced 10m rasters. Cross-year and unknown-ID spatial overlaps remain unverified. Original full scores remain preserved; use corrected A03 screening results and label original comparisons explicitly. No claim of Holm-adjusted significance: intervals are unadjusted F02 percentile intervals. pAUC uses actual background burden up to 30%, all three planned event slots with any-method-invalid as miss. Five frozen doses 0.05–0.25. Operating targets 15/20/25% are calibration targets, not identical realized burden. A04 fixed-original threshold effect confirms robustness to patch edge eligibility, not crop-damage ground truth. Other results (BARC etc.) not revalidated by these experiments.
