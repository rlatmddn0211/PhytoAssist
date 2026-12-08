# Fixed PhytoAssist workflow

The manuscript's fixed workflow uses 1,800 frozen AI Hub photographs, 20 from each of
90 plant-class, location and treatment combinations. The test includes 400 photographs
outside the AI Hub Training Source catalogue. The training and validation of the
whole-plant detector, species classifier and leaf detectors exclude the fixed test
photographs. The primary treatment classifiers also hold out the entire test location.
The photo-random comparison changes only the treatment classifiers and uses the same
photographs, front end, leaf crops and date rule.

## Frozen settings and results

- [Test manifest hash, component checkpoints and inference settings](workflow-settings.json)
- [Aggregate calibration, component and workflow results](reported-metrics.json)
- [Prototype app training and inference code](../../../../README.md#prototype-app)

Species acceptance uses the full-precision cutoff `0.9942572116851808`, reported as
`0.99426`. The separate calibration collection contained 104 targets and 92 non-targets
after screening non-targets in Dracaena, Sansevieria and Cactaceae. The screen excluded
nine photographs. At the fixed cutoff, 2 of 92 non-targets and 8 of 104 targets were
accepted. The PlantCLEF 2022 evaluation applies the same cutoff to an external cohort of
239 target and 307 non-target photographs.

In the fixed test, 952 of 1,800 photographs passed the species gate and 938 produced
treatment output. Joint species and treatment agreement was 403 of 1,800 with the
location-held-out classifiers and 798 of 1,800 with the matched photo-random classifiers.
The 24,705-photograph treatment split comparison has its own protocol and entry points.
[Matched treatment-classification comparison](../../../README.md#matched-treatment-classification-comparison)

## Source and entry points

| Manuscript analysis | Code |
| --- | --- |
| Frozen test construction and disjointness checks | [Freeze and audit the test photographs](../Independent_E2E/freeze_test.py), [check the front-end development manifests](../Independent_E2E/evaluate.py) |
| Front-end model development | [Whole-plant detector](../Independent_E2E/train_whole_plant.py), [species classifier](../Independent_E2E/train_species.py), [class-specific leaf detectors](../Independent_E2E/train_leaf_detectors.py) |
| Treatment classifiers | [Shared MobileNetV3-Large training recipe](../../R1_Comment1_SixClass_LOEO_20261112/scripts/common.py), [location-held-out training](../../All15_Experiments_20261115/scripts/train_fold.py), [matched photo-random split checks](prepare_control.py), [matched photo-random training](train_control.py) |
| Table 3 and Figure 5, frozen cohort and paired workflow | [Calibrate the cutoff and apply it to the fixed route](protocol.py), [compare both classifiers on identical leaf crops](paired.py), [aggregate results](summarize_results.py) |
| Table S5, external species identification and rejection | [Score the locked PlantCLEF 2022 sample](plantclef.py) |
| Table S6, leaf detection at 1,280 px | [Evaluate validation and fixed test annotations](leaf_detectors.py) |
| Table S7 and Supplementary Data S1, stage counts and treatment results | [Collect fallback, epoch and treatment metrics](collect_review_metrics.py), [compare probability averaging with the largest crop](compare_leaf_aggregation.py) |

## Replay the 1,800-photograph test

Use Python 3.10 or newer with TensorFlow, PyTorch, Ultralytics, NumPy, OpenCV and
setuptools. The checked CPU environment used TensorFlow 2.19.0, PyTorch 2.8.0,
Ultralytics 8.3.228, NumPy 2.1.3 and OpenCV 4.12. For an exact replay, obtain the
frozen cohort manifest and matching checkpoints from the authors and obtain the
source photographs from AI Hub. The checkpoint registry gives the relative paths
and expected SHA-256 digests. The reader streams photo bytes from their ZIP archives.

From this directory, check the manifest, date rule and model digests first.

```sh
python run_fixed_workflow.py --workspace /path/to/inputs --verify-only --compare-photo-random
```

The workspace has the `Sensors_Post_Review/` paths in `workflow-settings.json`.
For the inference command, supply a JSON object that maps each `image_archive_id`
in the manifest to its ZIP file. Paths can be absolute or relative to the JSON file.
For example, an entry can be `{"1": "/path/to/aihub/archive.zip"}`.

```sh
python run_fixed_workflow.py --workspace /path/to/inputs \
  --archive-map /path/to/archives.json --output /path/to/replay \
  --compare-photo-random
```

The output includes per-photograph predictions and `metrics.json`. Omit
`--compare-photo-random` to use the primary treatment classifiers alone.
The scripts in the table also preserve the recorded analysis implementation. Their
inputs include the calibration and evaluation manifests, development receipts,
source archive catalogue and cached predictions where specified. Keep the associated
files in the relative layout used by each script when replaying those stages.
