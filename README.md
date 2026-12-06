# PhytoAssist code and trained models

These notebooks prepare images and train the whole-plant detector, plant classifier, leaf detector, and irrigation-treatment classifier described in the PhytoAssist manuscript. `scheduling_reference.py` implements the watering-date rule used in the revision evaluation.

## Evaluation code

The evaluation scripts cover acquisition-setup splits, setup-level bootstrap, designated-leaf masking, image perturbations, full-workflow evaluation, and external PlantCLEF evaluation. [Evaluation scripts, inputs, and commands](reproducibility/README.md)

## Data and checkpoints

Obtain the horticultural photographs and matching annotation JSON through AI Hub. The source filenames carry the assigned irrigation-treatment codes. For the plant-identification workflow, supply YOLO-annotated detector splits and species-labeled photograph splits in the layouts below. [AI Hub Horticultural Plant Watering-Cycle Growth Data](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=71705)

The trained models and weights used for the archived inference workflow are available in [models/](models/). This directory contains the plant detector, the MobileNetV2 SavedModel, and the leaf detector and treatment classifier for each of the 15 plant species. [Checkpoint layout, input formats and class order](models/README.md)

## Run the notebooks

Set `WORK_DIR` in the first code cell of each notebook to the same workspace. The example path uses a Colab workspace. Set `plant_name` consistently in notebooks 01, 02, and 05. Use an empty output directory for each new split or training run so that earlier images and checkpoints are kept with their original run.

| Notebook | Inputs under `WORK_DIR` | Output |
| --- | --- | --- |
| [01 Prepare treatment images](notebooks/01_prepare_treatment_images.ipynb) | `data/aihub_images/<plant>/` with original `.jpg` files | `data/<plant>_dataset.zip` with `train/<treatment>/` folders |
| [02 Prepare leaf datasets](notebooks/02_prepare_leaf_datasets.ipynb) | Notebook 01 archive extracted to `data/<plant>_dataset/` and matching JSON files in `data/aihub_labels/<plant>/` | Leaf-detection and classification directories with `train`, `val`, and `test` splits |
| [03 Train the whole-plant detector and crop plant images](notebooks/03_train_plant_detector_and_crop.ipynb) | `data/plant_boxes/{train,validation}/` with YOLO `images` and `labels` folders, plus `data/plant_photos/{train,validation}/<species>/` | YOLOv8n checkpoint and detected crops in `data/plant_crops/` |
| [04 Train the plant classifier](notebooks/04_train_plant_classifier.ipynb) | `data/plant_crops/{train,validation}/<species>/` | MobileNetV2 SavedModel under `runs/` |
| [05 Train the leaf models](notebooks/05_train_leaf_models.ipynb) | The two output directories from notebook 02 | YOLO11n leaf detector and MobileNetV3-Large treatment classifier under `runs/` |

The preparation notebooks use pandas and OpenCV. The detector notebooks use Ultralytics and a CUDA GPU. The archived whole-plant detector records Ultralytics 8.3.228. The classifier notebooks use TensorFlow, NumPy, Pillow, and Matplotlib. The archived MobileNetV2 notebook specifies TensorFlow 2.13.0. Use a Python and CUDA environment compatible with the framework versions for the notebook you are running.

The notebooks retain the archived training settings. Workspace paths are configurable, the plant classifier uses TensorFlow's SavedModel export with the original serving signature, and notebook outputs are cleared. The leaf-preparation notebook draws a new source-photo split when run. See [models/](models/) for the archived inference checkpoints.

## Check the watering-date rule

Run the built-in checks against the delays in Supplementary Table S1 and the date examples using Python 3. The rule accepts a plant class, an irrigation-treatment prediction, a capture date, and a last-watering date.

```sh
python scheduling_reference.py
```
