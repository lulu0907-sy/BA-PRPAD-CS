# STEP07-F archive-only FIX02

Fixes local vs regional time axes. Reads the exact frozen clean cache time labels, compares the full score CSV axis, requires unique ordered regional membership, and uses local time columns for the whole-season MedianMAD helper. Stage4 selected-time reference and raw NC index retain their original meaning. No zero padding, truncation, new case selection, threshold changes or A-E reruns. Counts exact and archived rate tolerance 1e-7 unchanged. All three original cases are replayed (including the already passed case1), only three NCs are read.

Upload ZIP to tools, unzip -n, run `bash "$BASE/tools/STEP07F_ARCHIVE_FIX02/run_fix02.sh"`. New F_ARCHIVE_FIX02 timestamp output; original ZIP and prior failed F directories untouched.

BA/MeanSTD selected-time per-zone counts, MedianMAD whole-season summary only (not archived selected-time counts). No pixel-mask archive replay or time-keyed Table 1 cohort membership proof. No independent real damage labels.

Local regression uses actual STEP06 arrays and score-axis labels with regional axis lengths 50/48/51 from server log; independently computes MAD and seasonal summaries against printed historical values. Original helper and full archive tables/NCs not available locally; server replay required.
