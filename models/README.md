# PhytoAssist trained checkpoints

These are the model checkpoints and inference settings for the PhytoAssist paper. Keep the SavedModel folders intact so TensorFlow can find both the graphs and variable shards.

| Path under this directory | Model | Input for the paper evaluation |
| --- | --- | --- |
| `plant-detection/yolov8n.pt` | Whole-plant YOLOv8n detector | Original photograph at 640 px |
| `species-classification/mobilenet-v2/` | MobileNetV2 species classifier | 299 × 299 RGB plant crop as float32, scaled to `[-1, 1]` |
| `leaf-detection/<species>.pt` | One YOLO11n leaf detector per species | Original photograph at 1,280 px for the workflow and designated-leaf evaluations |
| `treatment-classification/<species>/` | One MobileNetV3-Large classifier per species | 224 × 224 RGB leaf crop as float32 in `[0, 255]` |

Load the TensorFlow models with `tf.saved_model.load` and use the `serving_default` signature. Load the detector checkpoints with `ultralytics.YOLO`. The archived inference audit used TensorFlow 2.19.0 and Ultralytics 8.3.228.

The [manifest](manifest.json) records the species output indices, the plant names and folder IDs, and the SHA-256 digest of every checkpoint file. The paper evaluation used the archived training notebook's treatment output order, `normal`, `overwatered`, `underwatered` (Dry). This label mapping is applied externally to the SavedModel outputs. The end-to-end and designated-leaf evaluations use the listed leaf detectors at 1,280 px.

[Source for the archived checkpoint collection](https://github.com/rlatmddn0211/KT_AI-X_Project/tree/de865658dfc366511e6a9fe791ef63e0ea6e2522/saved_model)
