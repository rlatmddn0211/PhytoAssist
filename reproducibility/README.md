# PhytoAssist evaluation code

These scripts accompany the evaluation in the PhytoAssist manuscript. The
`Sensors_Post_Review/` directory preserves the relative imports and input and output
locations used by the analyses. `SHA256SUMS` records the released script checksums.

- [Prototype app notebooks, checkpoints and app inference](../README.md#prototype-app)
- [Fixed PhytoAssist workflow code, calibration, paired test and checkpoints](Sensors_Post_Review/Round_2/Final_Pipeline_Evaluation/README.md)

## Matched treatment-classification comparison

The photograph-level comparison in manuscript Table 2 and Figure 3 uses one matched
24,705-photograph cohort. It compares the image-random and location-held-out training
protocols on the same photographs. [Split and crop preparation](Sensors_Post_Review/All15_Experiments_20261115/scripts/prepare_classification.py)
and [photograph-level scoring and setup bootstrap](Sensors_Post_Review/All15_Experiments_20261115/scripts/evaluate_classification.py)
provide the main entry points.

## Inputs and environment

Obtain the Horticultural Plant Watering-Cycle Growth Data from
[AI Hub dataset 71705](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=71705)
under its applicable terms. Obtain the [PlantCLEF 2022](https://www.imageclef.org/PlantCLEF2022)
photographs and their annotations under the corresponding terms. The [prototype
checkpoints](../models/README.md) and [scheduling reference](../scheduling_reference.py)
are in this repository. The [fixed workflow registry](Sensors_Post_Review/Round_2/Final_Pipeline_Evaluation/workflow-settings.json)
specifies the frozen test and checkpoint digests.
Cohort manifests, crop stores, the fixed-workflow weights and the corresponding
development and prediction receipts are separate inputs. To replay
a reported run, obtain the corresponding run inputs from the authors and keep their relative
locations and hashes. A fresh run generates its own cohort manifests, checkpoints and receipts
and should report its own results.

Use the command-line help and recorded runtime versions for each analysis. The historical
photo-level treatment analysis ran with TensorFlow 2.18.1 and the metal plugin on macOS.
The historical workflow used TensorFlow 2.19.0 and Ultralytics 8.3.228. The scripts also use
NumPy, OpenCV, Pillow, SciPy, scikit-learn, h5py and, for detector inference, PyTorch and
Ultralytics. Some historical launchers refer to the Python interpreters in the experiment
directories' .venv folders. Recreate those environments or run the component entry points
with their corresponding environments. The archive readers require local access to the
AI Hub archives at the paths specified by the catalogue. The hash-locked replay requires
the saved inputs and checkpoints.

## Analyses and entry points

The paths below are relative to the Sensors_Post_Review directory in this archive.

| Analysis | Implementation | Main inputs |
|---|---|---|
| Acquisition-setup split and matched image-random control | Reviewer1_Comments1_3_DataAudit_20261112/audit_dataset.py builds the archive inventory. R1_Comment1_SixClass_LOEO_20261112/scripts/prepare_data.py and R1_Comment1_All15_Data_20261115/scripts/freeze_all15.py prepare the held-out cohort. The RandomControl prepare_control.py and All15_Experiments_20261115/scripts/prepare_classification.py construct the matched development and test partitions. | AI Hub archives and annotations, source and crop manifests. |
| Whole-setup bootstrap and paired estimates | All15_Experiments_20261115/scripts/evaluate_classification.py contains the stratified setup bootstrap in bootstrap(). Round_2/Independent_E2E/evaluate.py and compare_treatment_locations.py contain the workflow-specific setup bootstrap. | Per-photograph predictions grouped by acquisition setup, the paired predictions for the matched comparison. |
| Designated-leaf masking | Pre_Manuscript_Analyses_20261127/design.py freezes the plans, mask_inputs.py prepares the masked crops, train_experiments.py executes the comparison and summarize_training.py aggregates it. The polygon masking implementation is in E6_Visible_Symptoms_Audit_20261124/prepare_samples.py. | Held-out and image-random manifests, annotated polygons, crops and frozen analysis plan. |
| Equal-area perturbation and Grad-CAM | Distribution_GradCAM_Design_20261116/prepare_design_assets.py and prepare_annotation_masks.py prepare the annotated inputs. extract_features_cams.py and run_annotation_occlusion.py calculate visual evidence and perturbation scores. build_results.py assembles the results. | Fixed photograph sample, leaf polygons, model registry, checkpoint exports and crops. |
| Fixed PhytoAssist workflow | [Final_Pipeline_Evaluation](Sensors_Post_Review/Round_2/Final_Pipeline_Evaluation/README.md) covers the 1,800-photo paired workflow, the 0.99426 gate, the PlantCLEF sample, detector tests and leaf aggregation. [Independent_E2E](Sensors_Post_Review/Round_2/Independent_E2E/) contains the test construction and front-end model training. | Frozen manifests, AI Hub archives and PlantCLEF images, development receipts, checkpoints, calendar rule and calibration set. |
| Earlier workflow evaluations | R2_Boston_E2E_1280_20261126/run_e2e.py and Round_2/Independent_E2E/compare_treatment_locations.py implement the earlier 1,572-photo route and 400-photo comparison. | The recorded inputs and checkpoints for each experiment. |
| Earlier external PlantCLEF and rejection analyses | PlantCLEF_Evaluation_20261111/tools/evaluate_detection_pipeline.py runs the fixed plant-crop route and evaluate_fixed_model.py computes the identification and rejection statistics. R2_OOD_Comparison_15Class_20261114 contains the separate score-comparison calibration, test and summary. | Frozen PlantCLEF target and non-target selections, external calibration collection, original species classifier and detector, and the plant-crop protocol. |

## Example invocations

Run from the Sensors_Post_Review directory with the inputs placed as described above.
Use `--volume` to point the archive inventory at your AI Hub archive directory.
The catalogue export helper accepts `--destination` and reads the saved inventory
and coverage files.

    python Reviewer1_Comments1_3_DataAudit_20261112/audit_dataset.py --volume /path/to/aihub/archives --parse-labels

    python All15_Experiments_20261115/scripts/prepare_classification.py
    python All15_Experiments_20261115/scripts/evaluate_classification.py --kind holdout
    python All15_Experiments_20261115/scripts/evaluate_classification.py --kind random

    python Pre_Manuscript_Analyses_20261127/train_experiments.py --scope mask
    python Pre_Manuscript_Analyses_20261127/summarize_training.py
    python Distribution_GradCAM_Design_20261116/prepare_annotation_masks.py
    python Distribution_GradCAM_Design_20261116/run_annotation_occlusion.py --kind holdout --model MODEL_ID

    python Round_2/Final_Pipeline_Evaluation/run_fixed_workflow.py --workspace /path/to/inputs --verify-only --compare-photo-random

    python R2_Boston_E2E_1280_20261126/run_e2e.py
    python Round_2/Independent_E2E/freeze_test.py
    python Round_2/Independent_E2E/run_pending.py --separate-leaf-workers
    python Round_2/Independent_E2E/compare_treatment_locations.py

    python PlantCLEF_Evaluation_20261111/tools/evaluate_detection_pipeline.py --run
    python R2_OOD_Comparison_15Class_20261114/run_comparison.py calibration
    python R2_OOD_Comparison_15Class_20261114/run_comparison.py test
    python R2_OOD_Comparison_15Class_20261114/summarize_comparison.py

MODEL_ID is a model key in the frozen perturbation registry. The 400-photo comparison
reads the frozen independent predictions. The separate calibration and test stages
preserve the thresholds and model settings associated with each reported protocol.
