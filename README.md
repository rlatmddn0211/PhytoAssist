# PhytoAssist

<a href="./paper/sensors-26-07975.pdf"><img align="right" width="145" src="./paper/page-1.png" alt="First page of PhytoAssist. Open the full 18-page paper."></a>

**[Read the paper on GitHub](./paper/sensors-26-07975.pdf)** · [Download PDF](https://raw.githubusercontent.com/rlatmddn0211/PhytoAssist/main/paper/sensors-26-07975.pdf) · [Publisher's page](https://www.mdpi.com/1424-8220/26/24/7975)

**PhytoAssist: Image-Based Watering Decision Support for Indoor Plants and the Effect of Evaluation Protocol on Irrigation-Treatment Classification**

Seungwoo Kim\*, Jungwoo Kim\*, Serih Yu, Yerin Song, Yeongju Sim, Minjun Choi, Suwon Kang, and Heenam Yoon  
<sub>\* Equal contribution and shared first authorship</sub>

*Sensors* **26**(24), 7975 · 16 December 2026 · DOI `10.3390/s26247975`  
<sub>© 2026 the authors. The published PDF and its first-page preview are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</sub>

<br clear="right">

<details>
<summary>Cite this paper (BibTeX)</summary>

```bibtex
@article{kim2026phytoassist,
  author = {Kim, Seungwoo and Kim, Jungwoo and Yu, Serih and Song, Yerin and
            Sim, Yeongju and Choi, Minjun and Kang, Suwon and Yoon, Heenam},
  title = {{PhytoAssist}: Image-Based Watering Decision Support for Indoor Plants
           and the Effect of Evaluation Protocol on Irrigation-Treatment Classification},
  journal = {Sensors},
  year = {2026},
  volume = {26},
  number = {24},
  pages = {7975},
  doi = {10.3390/s26247975},
  url = {https://www.mdpi.com/1424-8220/26/24/7975}
}
```

</details>

## Overview

PhytoAssist uses plant photographs and a scheduling rule to propose candidate watering
or reassessment dates. Table 1 of the paper describes the roles below.

## Prototype app

The prototype app was used in the descriptive cultivation observations of monstera,
lady palm, and ZZ plant. The published training notebooks and model checkpoints
support this implementation.

- [Prototype training notebooks](notebooks/)
- [Prototype model checkpoints and class order](models/README.md)
- [Prototype inference code in the source repository](https://github.com/rlatmddn0211/KT_AI-X_Project/blob/de865658dfc366511e6a9fe791ef63e0ea6e2522/app/model_loader.py)

## Fixed PhytoAssist workflow

The fixed PhytoAssist workflow was evaluated on 1,800 frozen AI Hub photographs using
a species acceptance threshold of `0.99426`. The paired comparison holds the front end,
leaf crops and date rule fixed while changing how the treatment classifiers were trained.

- [Evaluation and training entry points, input layouts, and replay commands](reproducibility/Sensors_Post_Review/Round_2/Final_Pipeline_Evaluation/README.md)
- [Frozen settings and checkpoint SHA-256 hashes](reproducibility/Sensors_Post_Review/Round_2/Final_Pipeline_Evaluation/workflow-settings.json)
- [Aggregate results for the fixed test, component checks, and PlantCLEF](reproducibility/Sensors_Post_Review/Round_2/Final_Pipeline_Evaluation/reported-metrics.json)

## Matched treatment-classification comparison

Figure 3 and Table 2 compare image-random and location-held-out treatment classification
on the same 24,705 photographs. The `95.63%` and `40.40%` results describe this matched
comparison. [Split construction, evaluation, and additional analyses](reproducibility/README.md#matched-treatment-classification-comparison)

## Data

Obtain the source photos and annotation JSON from
[AI Hub dataset 71705](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=71705).
The source filenames carry the assigned irrigation-treatment codes. The external species
identification and rejection evaluation uses [PlantCLEF 2022](https://www.imageclef.org/PlantCLEF2022).

## Watering-date rule

Run the built-in checks against the delays in Supplementary Table S1 and the date examples using Python 3. The rule accepts a plant class, an irrigation-treatment prediction, a capture date, and a last-watering date.

```sh
python scheduling_reference.py
```

## Run the prototype training notebooks

Set `WORK_DIR` in the first code cell of each notebook to the same workspace. The example path uses a Colab workspace. Set `plant_name` consistently in notebooks 01, 02, and 05. Use an empty output directory for each new split or training run so that earlier images and checkpoints are kept with their original run.

| Notebook | Inputs under `WORK_DIR` | Output |
| --- | --- | --- |
| [01 Prepare treatment images](notebooks/01_prepare_treatment_images.ipynb) | `data/aihub_images/<plant>/` with original `.jpg` files | `data/<plant>_dataset.zip` with `train/<treatment>/` folders |
| [02 Prepare leaf datasets](notebooks/02_prepare_leaf_datasets.ipynb) | Notebook 01 archive extracted to `data/<plant>_dataset/` and matching JSON files in `data/aihub_labels/<plant>/` | Leaf-detection and classification directories with `train`, `val`, and `test` splits |
| [03 Train the whole-plant detector and crop plant images](notebooks/03_train_plant_detector_and_crop.ipynb) | `data/plant_boxes/{train,validation}/` with YOLO `images` and `labels` folders, plus `data/plant_photos/{train,validation}/<species>/` | YOLOv8n checkpoint and detected crops in `data/plant_crops/` |
| [04 Train the plant classifier](notebooks/04_train_plant_classifier.ipynb) | `data/plant_crops/{train,validation}/<species>/` | MobileNetV2 SavedModel under `runs/` |
| [05 Train the leaf models](notebooks/05_train_leaf_models.ipynb) | The two output directories from notebook 02 | YOLO11n leaf detector and MobileNetV3-Large treatment classifier under `runs/` |

The preparation notebooks use pandas and OpenCV. The detector notebooks use Ultralytics and a CUDA GPU. The prototype whole-plant detector records Ultralytics 8.3.228. The classifier notebooks use TensorFlow, NumPy, Pillow, and Matplotlib. The MobileNetV2 notebook specifies TensorFlow 2.13.0. Use a Python and CUDA environment compatible with the framework versions for the notebook you are running.

The notebooks retain the prototype training settings. Workspace paths are configurable, the plant classifier uses TensorFlow's SavedModel export with the original serving signature, and notebook outputs are cleared. The leaf-preparation notebook draws a new source-photo split when run. See [models/](models/) for the prototype checkpoint collection.
