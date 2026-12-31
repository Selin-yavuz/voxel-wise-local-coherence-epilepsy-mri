# Changes in 3.0.0

This release implements the revised manuscript. Recompute from the original and stripped NIfTI pairs in a new output directory. Earlier score tables, thresholds and candidate coordinates cannot be assumed compatible.

- Raise the entire coherence ratio to the chosen power, then divide directly by the selected adjustment. Preserve signed differences for power 1.
- Exclude incomplete neighborhoods and undefined ratios. Set the population standard deviation of an exactly constant sample to zero before division. This prevents a rounded mean from creating a spurious nonzero denominator. No tolerance is applied to small, genuinely nonzero differences.
- Use subject-level stratified folds, training-only threshold selection and explicit post-validation ranking. Report selection and held-out performance separately.
- Use one scoring implementation for batch maxima, candidate coordinates and native maps. Processing complete neighborhoods in blocks reduces memory use.
- Generate Tables 1–4, candidate images, the review workbook, heatmaps and paired score/MRI views. Missing scans remain distinct from scans with no detections.
- Test the score equations, native coordinates, ROI geometry, power selection, import and review workflows with synthetic inputs.

The earlier archived software release has its own citation. Use the version identifier and archive for the code actually run.
