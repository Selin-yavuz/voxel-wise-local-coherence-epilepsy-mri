# Voxel-wise local coherence in epilepsy MRI

Python implementation of *A Voxel-wise Local Coherence Analysis Framework for Detection of Non-lesional Epileptogenic Abnormalities on Routine MRI*.

The pipeline scores 2D MRI neighborhoods, evaluates subject-level classifications and exports candidate locations for anatomical review. A candidate is a local intensity abnormality. Its location does not establish epileptogenicity. This research software has no validated diagnostic use.

## Install and test

Run from the repository root with Python 3.12. The tests generate synthetic images and need no study data.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-study.txt -e ".[dev]"
python -m pytest -q
python scripts/run_artificial_focus_test.py
```

## Set up private folders

The defaults are `data/` and `outputs/`. If your scans are elsewhere, set the path once per terminal session. Use an empty results directory when changing versions or inputs.

```bash
export VIC_DATA_DIR="/path/to/private/data"
export VIC_OUTPUTS_DIR="/path/to/private/results-v3"
```

Keep images, DICOM headers, ID mappings, demographics, output tables and completed workbooks private. Conversion alone does not de-identify data.

## Start with the files you have

| Starting files under the data directory | First action |
| --- | --- |
| DICOM series in `dicom_data/<cohort>/<case>/<sequence>/` | `python scripts/run_step1_ingest_dicom.py` |
| One NIfTI per `nifti/<cohort>/<case>/<sequence>/` | `python scripts/run_step1_ingest_dicom.py --no-convert` |
| Organized scans in `ordered_data/<cohort>/<sequence>/<ID>.nii.gz` | Start at step 2 |
| Organized scans and matching `stripped_data/` files | Start at step 3 |

Use the cohort names `patients` and `controls`. See [default settings](config/default.yaml) for sequence names. Keep each subject ID unique and consistent across sequences. Omit unavailable sequences.

### Step 2 · Skull stripping

Requires a configured FreeSurfer SynthStrip installation. The first command prepares a shell script. The second runs it.

```bash
python scripts/run_step2_skullstrip_cmds.py
bash "${VIC_OUTPUTS_DIR:-outputs}/skullstrip_commands.sh"
```

### Steps 3–6 · Subject folds, scan scores and evaluation

```bash
python scripts/run_step3_make_cv_split.py
python scripts/run_step4_mrc_compute.py
python scripts/run_step5_store_h5.py
python scripts/run_step6_cv_stat.py
python scripts/run_tables.py
```

Table 1 needs scanner metadata from step 1. Table 2 needs a private `demographics.csv` in the data directory with `case_id,age,sex` (years and F/M or K/E). Missing optional inputs are skipped. Use `--metadata`, `--demographics` or `--tables 3` for individual exports.

### Candidate review and figures

```bash
python scripts_visualization/plot_figure1.py
python run_candidate_pngs.py
python scripts/run_review.py create
```

Use `--ranks 1` for a single set or `--tables-only` to skip individual images. The combined workbook requires detection tables for every ranked set. The illustrated sequence and case must be available locally.

Open `review_pngs/Top_10_case_review.xlsx`. Enter the number of detections outside brain tissue next to each total. Enter 0 if all are within brain tissue. Leave unfinished entries blank. Save the workbook, then run

```bash
python scripts/run_review.py read
python scripts_visualization/plot_figure3.py
```

| Output | Location relative to the results directory |
| --- | --- |
| Fold assignments and performance | `tables/case_labels_cv.xlsx`, `tables/cv_single_*.csv` |
| Manuscript tables | `tables/Table_1.csv` through `tables/Table_4.csv` |
| Locations and review PNGs | `review_pngs/tables/`, `review_pngs/figures/Parameter_Set_*/` |
| Review totals | `tables/review_summary.csv` |
| Workflow schematic and heatmaps | `figures/Figure_1.png`, `figures/Figure_2.png`, `figures/Reviewed_counts.png` |
| Score map and matching MRI | `figures/score_map_examples/` |

With the study data, run `python scripts/check_study.py --review` to check the published aggregate results.

The workflow schematic summarizes the method. The manuscript’s manually composed Figure 1 includes private MRI panels. Figure 2 reports pre-review detections. Figure 3 defaults to the study’s square ROI example. Select another case and rank when using your data.

See [reproduction instructions](REPRODUCE.md) for formulas, study checkpoints, the optional threshold sweep and native maps. See [changes](CHANGELOG.md) before reusing earlier outputs.

## Citation and license

Cite the associated manuscript and the exact code version used. [Software citation](CITATION.cff) · [MIT license](LICENSE).
