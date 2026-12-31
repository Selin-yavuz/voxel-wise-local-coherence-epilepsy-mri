# Reproducing the study

## Same input, same subject

For a direct comparison, use the same NIfTI arrays, stripped volumes, filenames and fold assignments. Start in an empty output folder. Do not mix scores from different implementations. The default configuration uses five stratified folds and seed 42. The fold file is `outputs/tables/case_labels_cv.xlsx`.

For example, the same scan appears in these two locations.

```text
data/ordered_data/patients/t1_tra/P001.nii.gz
data/stripped_data/patients/t1_tra/P001.nii.gz
```

A subject may lack a sequence. Each included original must have a matching stripped file on the same grid. The smallest dimension is treated as the slice axis. This assumption should be checked for new protocols.

Step 1 assigns IDs by sorting case folders within each cohort. Keep one series per sequence folder. For existing organized scans, step 3 can infer the roster directly when the mapping file is absent.

## Score and selection

The scorer crops the stripped volume, clips intensities using its 1st and 99th percentiles and excludes normalized zeros. Only complete 2D neighborhoods contribute. Population standard deviations are calculated with and without the center voxel.

```text
CR1 = SD_all / SD_neighbors
CR2 = (SD_all − SD_neighbors) / SD_all
CR3 = (SD_all − SD_neighbors) / SD_neighbors
score = (CR_x)^p / AO_y
```

The difference is signed. Power applies to the whole ratio. Each adjustment divides that powered ratio directly. Identical sample intensities give an exact zero SD, including when a floating-point mean would differ slightly from the common value. In Table 3, i₀ is the center intensity. i_ADmed and i_ADmid are its absolute deviations from the global median and midrange. A zero deviation uses the smallest positive deviation in that map. Undefined ratios are excluded. The subject score is the maximum valid score for that scan and configuration.

In each fold, training AUC must reach 0.70. Choose the smallest observed training score giving training specificity ≥ 0.90. A score equal to the threshold is positive. Use that threshold unchanged for held-out subjects.

Require all five training folds to pass and mean held-out sensitivity ≥ 0.50. Rank by mean held-out sensitivity, mean held-out specificity and mean training AUC. For configurations differing only in power, retain the better one and prefer p = 1 on an exact tie. Performance estimates reflect selection on these same folds.

The scorer uses AO1 through AO8 in this order.

```text
1, i₀, i_ADmed, i_ADmid, i₀·i_ADmed, i₀·i_ADmid, i_ADmed·i_ADmid, i₀·i_ADmed·i_ADmid
```

The median, minimum and maximum are computed over positive normalized values in the cropped volume. The midrange is half the sum of the minimum and maximum. If a deviation map has no positive entry, its adjusted scores are undefined. The batch run rejects a scan with an undefined maximum. PR, SR, PW and STEP in output filenames correspond to CR, AO, p and n. MRC denotes the maximum score for a scan and configuration.

## Candidate maps and Figure 3

### Option 1. Select the case and model

Edit `SETTINGS` near the top of `scripts_visualization/plot_figure3.py` and run the first command. The second and third commands show equivalent ways to specify the study example in Terminal. Choose one.

```bash
python scripts_visualization/plot_figure3.py
python scripts_visualization/plot_figure3.py --case P001 --rank 4 --candidate 1
python scripts_visualization/plot_figure3.py --case P001 --sequence t1_tra --shape square --cr 2 --ao 8 --n 2 --power 2 --candidate 1
```

`--rank` selects the parameter set. `--candidate` selects a detection within that case and set, starting at 1 for the highest score. Use all six model settings together for an exact match in `outputs/tables/cv_single_top10.csv`. The ranking supplies the mean training-fold threshold.

For the circular example shown in Figure 1, use `--case P001 --rank 1 --candidate 1`. No candidate PNGs are required. The script looks up native coordinates in the saved candidate CSV and checks the score map against the MRI pair. If that CSV is absent, it computes detections directly from the original and stripped NIfTI volumes under `VIC_DATA_DIR` (default `data/`). It saves an example when anatomical review cannot be verified.

### Option 2. Select a saved PNG

Drag the original slice or zoom PNG into the terminal after `--candidate-png`. Keep the PNG in its parameter set folder.

```bash
python scripts_visualization/plot_figure3.py --candidate-png "path/to/candidate.png"
```

The folder identifies the parameter set. The rank in the filename orders candidates within that case. The script reads the ROI shape, step n, scoring parameters and threshold from the ranking table and matches the processed coordinates to the native voxel.

### Reading the four panels

Panels A and C display the coherence score at each voxel. The center of panel C corresponds to the candidate in panel D. Only the MRI panels (B and D) show the blue candidate marker and the red ROI outline. The red circle has radius n measured between pixel centers, including centers on the boundary. The red square spans 2n + 1 pixels on each side. Fine grid lines in D show the MRI pixels used to calculate the candidate's score.

The white dashed box spans the ROI plus five native pixels on every side. Its width is 2n + 11 pixels, giving 13 × 13 pixels for n = 1. Both detail panels show exactly that window. Use `--zoom-pixels` to override the width without changing the ROI.

Both numbered candidate and PNG selection save a Figure 3 when the anatomical review retained all detections for that case and set. Otherwise they save an example. For a partially retained case, use the manual coordinate option below after confirming the individual voxel.

### Native maps and manual coordinates

For visualization, use the mean training-fold threshold for each rank. The commands below use the first-ranked set by default. Replace the example ID with a case in your files.

```bash
python run_candidate_pngs.py --check
python scripts/run_ranked_map.py --case P001
python scripts_visualization/plot_figure2.py
python scripts_visualization/plot_figure3.py --case P001
```

The last command creates a four-panel **example** using the highest score. The two columns show matching native coordinates. Only the MRI panels carry ROI and center markers. Choose an anatomically reviewed candidate for the final figure.

1. Find the selected voxel in `outputs/review_pngs/tables/rank_01_all_voxels.csv`.
2. Take its zero-based `orig_i`, `orig_j`, `orig_k` indices. The filenames use processed coordinates.
3. Append `--voxel I J K` to the Figure 3 command, replacing the letters with those indices. Use `--review path/to/form.xlsx` for an existing form.

The script checks that the voxel was detected and that the case has a retained candidate. Only the reviewer can identify which voxel was retained from a case with multiple detections. Figure 3 is saved under `outputs/figures/score_map_examples/`.

## Optional analyses

Step 7 explores thresholds for a model family. Step 8 extracts coordinates for one family. Their defaults match the study's first-ranked configuration. The batch PNG command instead reads all parameters and thresholds from your ranking.

```bash
python scripts/run_step7_threshold_sweep_focus.py
python scripts_visualization/plot_focus_threshold_sweep.py
python scripts_visualization/plot_spec_sens_curves.py
python scripts/run_step8_extract_suspicious_voxels.py
```

Step 9 writes native score and mask volumes plus optional overlays. Run `python scripts/run_step9_make_native_maps.py --case-ids P001` to select one subject for the default configuration.

## Compare a fresh run

```bash
python scripts/compare_runs.py ../previous_outputs
```

Supply the earlier folder containing `tables/` and `h5/`. The comparison checks subject folds, fold metrics, retained configurations, rank order, thresholds and per-scan scores. It also checks native coordinates and scores when the reference contains ranked candidate CSVs. Floating-point comparisons use a relative tolerance of 1e-10 and an absolute tolerance of 1e-12.

With the study inputs, the checkpoints are 303 scans, 145,440 subject scores, 2,400 configurations, 12,000 fold evaluations and 44 retained configurations. Set 1 uses a circular ROI, n = 1, CR3, AO3 and p = 2. Its mean threshold is 10,650.087. The expected 49 candidates occur in 24 subjects. The ten sets contain 4,508 detections counted separately by set. A voxel can occur in more than one set.

## Study checks

Use `python scripts/check_study.py` after step 6 with the original study inputs. Append `--review` after reading the completed workbook. This check is specific to the study, so different datasets should yield different numbers.

| Selection stage | Configurations |
| --- | ---: |
| Five sequences × 480 settings | 2,400 |
| Training criteria met in all five folds | 146 |
| Mean held-out sensitivity ≥ 0.50 | 49 |
| After collapsing power variants | 44 |
| Selected for visualization | 10 |

The 44 configurations comprise 39 axial and five sagittal T1-weighted settings. Set 1 mean training AUC, held-out sensitivity and held-out specificity round to 0.766, 0.657 and 0.893. The 49 Set 1 detections include 45 in 22 people with epilepsy and four in two controls. The review retained all 49. Across the ten sets, 4,485 of 4,508 detections were within brain tissue. Counts are per set and may include the same location more than once.

The fixed visualization threshold does not determine cross-validation sensitivity or specificity. The reported estimates are exploratory because held-out results informed configuration selection. Reproducing the study requires the private images, original assignments and human review. The repository contains none of those inputs.
