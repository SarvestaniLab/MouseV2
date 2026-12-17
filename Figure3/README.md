# Figure 3F/G: tuning differences after accounting for retinotopy

This package reproduces panels F and G of the locked manuscript **A single
complex V2 in mouse visual cortex**. It reanalyzes Han et al. (2022) tuning data
using the preserved manual registration to Zhuang et al. (2017) retinotopic maps.

There is one analysis: the manuscript's iterative Gaussian-tail imputation and
least-squares fit, with 0–4 octave bounds for both metrics (0.02–0.32 cycles/degree
for SF and 0.5–8 Hz for TF). Both planes include 15,254 cells; displayed
within-bound populations contain 12,105 SF cells and 10,291 TF cells.

## Reproduce the panels

From the repository root, create a separate environment:

```sh
python3.13 -m venv .venv-figure3
source .venv-figure3/bin/activate
python -m pip install -r Figure3/requirements.txt
python Figure3/refine_panels_fg.py
python -m unittest discover -s Figure3/tests -v
```

On Windows, use `py -3.13` and `.venv-figure3\Scripts\Activate.ps1`.
Outputs are `Figure3/output/figure3_fg.png`, `.svg`, `_summary.json`, and
`_manifest.json`. Use `--output-dir PATH` to choose another destination.
The renderer requests Arial; install it for the intended typography. A fallback
font changes appearance but not numerical results.

## Validation

The tests check the input table, selected areas, fit coefficients, and manuscript
cell counts. The pinned dependencies were originally validated on Windows with
Python 3.13.2. The current package also passed tests and rendered on Python 3.12.4
with NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1, and Matplotlib 3.8.4; the pinned
environment and public download were not rerun during this cleanup.

The output manifest records the CRLF-normalized input hash and raw PNG/SVG
hashes. Image hashes can vary with operating system and fonts; the command does
not assert image identity with the manuscript PDF.

## Package contents

- [METHODS.md](METHODS.md): figure legend, analysis, and interpretation limits.
- [DATA.md](DATA.md): source attribution, input hashes, and public-source reconstruction.
- `panels_fg.py` and `refine_panels_fg.py`: analysis and figure rendering.
- `source_reconstruction/`: download, extract, and compare the source table.
- `data/`: bundled cell table and source-file provenance.
- `tests/`: numerical regression checks.

This package covers panels F/G; panels A–E are outside its scope.
