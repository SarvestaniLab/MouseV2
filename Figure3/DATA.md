# Data provenance

The bundled `data/han2022_figure3fg_legacy_registration.csv` is a compact,
derived analysis table containing the reliable cells and variables required for
Figure 3F/G. It contains 26,046 rows. Its SHA-256 after normalizing text
line endings to CRLF (the convention used by the regression test and renderer) is:

```text
e9704ac3c81f977bb02370ede617e59c456afdc0f4f8f0316a2a6e1eb5eb7247
```

A checkout with LF line endings has raw-file SHA-256
`d351855736cd1fc97ff3b5d985031e3d191393378907ea1f886e33fa4d65b5ac`.
These files contain identical table values. The figure output manifest records
the normalized input hash.

The table records area and animal identifiers, registered azimuth and elevation,
eccentricity from the analysis focea, and preferred spatial and temporal
frequency in octave coordinates. V1 and POR/P rows are retained for provenance
but excluded from the F/G plane fits and plots.

`data/provenance_legacy_registration.json` records source-file names, byte
sizes, SHA-256 hashes, row counts, and transformation notes from the original
extraction. Its `artifact` and `generator` fields retain the names used at
extraction time; the current reconstruction entry point is
`source_reconstruction/extract_han2022_data.py`. The large raw
source files are not redistributed here, but the table can be regenerated from
their public locations using the reconstruction commands below.

## Source dataset

Han X, Vermaercke B, Bonin V. Diversity of spatiotemporal coding reveals
specialized visual processing streams in the mouse cortex. *Nature
Communications* 13, 3249 (2022).
<https://doi.org/10.1038/s41467-022-29656-z>

The authors make the cell-location/tuning archive and related data available
through Figshare:
<https://doi.org/10.6084/m9.figshare.18415925>.

The Figshare item is marked Creative Commons Attribution 4.0 International:
<https://creativecommons.org/licenses/by/4.0/>. The public-data audit matched
the five Han archive members used by the extractor to the recorded
provenance hashes and reproduced this CSV byte-for-byte.

This derived table changes the source material by selecting reliable cells,
applying the preserved coordinate registrations, clipping to the manuscript
retinotopic ranges, and computing octave and eccentricity variables.

## Retinotopic atlas

Registered azimuth and elevation values use maps from:

Zhuang J, Ng L, Williams D, Valley M, Li Y, Garrett M, Waters J. An extended
retinotopic map of mouse cortex. *eLife* 6:e18372 (2017).
<https://doi.org/10.7554/eLife.18372>

Users should cite both source studies when using this derived table or the
reproduced panels.

Source-data attribution is separate from software licensing. An explicit
software license for the parent repository remains a release requirement.

## Public-source validation

The audit on 2026-10-28 reproduced the table byte-for-byte: 26,046 rows,
23,499 with finite registered retinotopy, and zero numerical differences.
The fitted coefficients also matched; the regression tests retain those
reference results. This is a dated audit, not a fresh public-download check.

The five Han inputs from Figshare file `49816254` matched the source provenance
hashes. The Zhuang maps came from public commit
`8d8c61dc34b7798058510a7f0661a49fc7350255` of SarvestaniLab/MouseV2.
The public altitude MAT file's raw hash differed from the original provenance
hash, but it produced the identical table; the azimuth MAT hash matched.

## Rebuild the table from public sources

Run these commands from the `Figure3` directory after installing
`requirements.txt`. The single-line commands below work in Bash and PowerShell.

### 1. Download the required Han archive members

The downloader uses HTTP range requests, so it retrieves only the five needed
members of the larger Figshare ZIP. Each file is checked against the hashes in
the bundled provenance manifest.

```sh
python source_reconstruction/fetch_public_han_inputs.py --output-root work/source --provenance data/provenance_legacy_registration.json
```

### 2. Obtain the public Zhuang map arrays

The two arrays are pinned to the public commit used by the audit. Fetching
that commit directly avoids depending on the continued existence of a branch.

```sh
git init work/public_mousev2
git -C work/public_mousev2 remote add origin https://github.com/SarvestaniLab/MouseV2.git
git -C work/public_mousev2 fetch --depth 1 origin 8d8c61dc34b7798058510a7f0661a49fc7350255
git -C work/public_mousev2 checkout --detach 8d8c61dc34b7798058510a7f0661a49fc7350255
```

### 3. Reconstruct and compare

```sh
python source_reconstruction/extract_han2022_data.py --source-root work/source --zhuang-root work/public_mousev2/Figure2/data/zhuang2017 --output work/reconstructed.csv

python source_reconstruction/compare_reconstruction.py work/reconstructed.csv data/han2022_figure3fg_legacy_registration.csv --output work/comparison.json
```

Expected results:

- 26,046 rows;
- 23,499 rows with finite registered retinotopy;
- CSV SHA-256 after CRLF normalization (see above):
  `e9704ac3c81f977bb02370ede617e59c456afdc0f4f8f0316a2a6e1eb5eb7247`;
- `all_values_match: true` and zero maximum numeric delta in every column;
- `exact_file_match: true` when CSV line endings also match.

The comparator fails on value differences; line-ending-only differences are
reported separately.

Downloaded source data and generated files belong under `work/`, which the
package `.gitignore` excludes.
