# Reproduce the results

## Google Colab

[Open the notebook](https://colab.research.google.com/github/evidenceworks/information-service-timing/blob/main/notebooks/reproduce.ipynb) in a CPU runtime and select **Run all**. It retrieves the inputs automatically, verifies their checksums and evaluates the stored predictions. Full evaluation is the default: 171 numerical outputs, 56 joint-sensitivity settings and six figures. Progress shows completed analyses and elapsed time, including while longer analyses are running.

Download `information_service_results.zip` when the run finishes. If the automatic download is blocked, use Colab's Files pane. The notebook uses a Git commit whose scientific manifest matches its pinned digest. The archive records that commit, the manifest digest, dependency versions and verification results.

## Local evaluation

Open `notebooks/reproduce.ipynb` from the extracted repository, or run the following commands from the repository root:

```sh
python -m pip install -r requirements-figures.txt
python -B -m unittest discover -s code -p 'test_*.py' -v
python -B reproduce.py --output-dir outputs/results
```

The runner limits concurrent analyses to the available CPU and memory. Add `--workers 1` to run them sequentially, or `--workers 2` to allow at most two at a time.

The last command evaluates the stored predictions, reconstructs alert histories and checks numerical results, proof certificates and witness replays. It compares schemas, keys and values with the released references. In two prior-threshold monthly tables, training-count, calibration-count, window-end and estimator-version columns are fitting metadata unavailable from stored scores; the declared comparison excludes only those columns.

### Joint sensitivity

```sh
python -B extensions/calendar_quality/combined/combined_check.py \
  --repository . --output-dir outputs/results/combined
```

This checks all 56 settings that combine unresolved quality signs with missing reception.

### Figures

```sh
python -B code/generate_figures.py --output-dir outputs/results/figures
```

The six figures are exported as PDF, SVG, 350 dpi PNG and TIFF at 1,000 dpi (1,200 dpi for Figure 4), with their plotting data. The individual programs under `code/` are `figure_timing_design.py`, `figure_matched_tasks.py`, `figure_decision_opportunity.py`, `figure_service.py`, `figure_paired_gains.py` and `figure_historical_interactions.py`; they share `figure_common.py`. Rendering uses an installed serif font, so appearance can vary by environment while source values remain unchanged.

### Results archive

After the numerical evaluation, joint sensitivity and figures finish, create the ZIP:

```sh
python -B code/export_results.py --repository . --results outputs/results \
  --output outputs/information_service_results.zip
```

## Finding results

The archive's `study_index.csv` maps article, supplementary and Data S1 entries to exported files and the relevant selections. `results_index.csv` lists every generated file with its original path and checksum. Results are grouped under `prices/`, `category_decisions/`, `alert_timing/`, `calendar_bounds/` and `service_choices/`. Figures are in `figures/` and logs in `diagnostics/`.

The repository [article and Data S1 index](results_index.csv) and [supplementary index](supplementary_results_index.csv) identify the numerical sources. Figure S1 shows paired gains. Figure S2 shows the interaction I for each historical period, with seven-day and whole-month resampling intervals.

## Source reconstruction

To reconstruct the 2025–2026 analytical panel from the archived responses:

```sh
python -B extensions/source_access/reconstruct_from_snapshots.py \
  --months 2025-01:2026-10 --output-dir outputs/source_reconstruction
```

The comparison covers 64,224 quarter-hour rows and 72 fields, including missingness. The [data dictionary](../data_dictionary.md#source-records) describes source availability and the incomplete 2024 archive. Panel reconstruction is separate from the default evaluation.

## Model fitting

Install the fitting dependencies before running a refit:

```sh
python -m pip install -r requirements-refit.txt
```

The following programs accept separate output directories:

```sh
python -B code/refit_thresholds.py default outputs/refit_default
python -B code/refit_thresholds.py roundtrip outputs/refit_roundtrip
python -B extensions/current_reference/matched_target_refit.py . outputs/refit_matched
python -B extensions/parser_sensitivity/independent_matched_refits.py . outputs/refit_parser
python -B reproduce.py --refit-persistence --output-dir outputs/refit_persistence
```

The last command refits 280 minute-ten and 160 earlier-deadline persistence models and evaluates their decisions. Category and full-product fitting programs are supplied with their inputs and specifications.

The historical programs below write analytical files into the repository. Run them in a separate copy:

```sh
python code/relative_timing.py
python code/models.py
python code/physical.py
python code/full_product.py
```

Original estimation used pandas 3.0.1, NumPy 2.3.5 and scikit-learn 1.8.0. The parsing sensitivity used pandas 2.2.3 with the same NumPy and scikit-learn versions. Stored-score evaluation uses the pinned evaluation requirements. Exact tree predictions can depend on decimal parsing and library versions.

The earlier-deadline evaluation checks panel and history hashes, verifies the stored design digest against [specification lineage](../provenance/specification_lineage.csv) and checks the current specification separately. Its `early_input_lineage.json` records both digests; new fits record the current specification digest. The [methods](../methods.md) describe the exploratory design and interpretation of these evaluations.

The fixed-policy category comparison can also be replayed from local inputs:

```sh
python -B extensions/operational/pilot/pilot.py --output-dir outputs/category_fixed_policy
```

## Historical reported results

`reference/historical_native_budget_levels.csv` preserves eleven native-budget levels at their reported six-decimal precision. The compact and expanded local/augmented pairs reconcile with saved decisions. Seven initial baseline score vectors are unavailable, so those rows are reported historical results outside the 171 regenerated outputs. Their [provenance record](historical_native_budget_provenance.json) identifies the source.
