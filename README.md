# Parking Space Allocation using CNN and Computer Vision

**Final Year Project – EC3319** · Upendra Neupane (00021588) · Supervisor: Mr. Ramesh Paudyal

This is a complete, working system. It watches a parking lot through a camera or video, uses a **Convolutional Neural Network (CNN)** to decide whether every parking slot is **occupied or vacant**, and shows the result live on a **web dashboard**. On request it also **allocates the nearest vacant space** to a driver.

![Dashboard](reports/dashboard_screenshot.png)

---

## 1. Results

| Evaluation (images never used in training) | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Whole held-out test set** (3,934 slot images) | **99.47 %** | 99.62 % | 99.71 % | 99.67 % |
| Lot A test images (2,312) | 100 % | 100 % | 100 % | 100 % |
| Lot B test images (1,064) | 100 % | 100 % | 100 % | 100 % |
| **Real SUNNY weather**, CNRPark-EXT (175) | 95.43 % | 98.46 % | 95.52 % | 96.97 % |
| **Real OVERCAST weather**, CNRPark-EXT (76) | 98.68 % | 100 % | 97.50 % | 98.73 % |
| **Real RAINY weather**, CNRPark-EXT (143) | 99.30 % | 96.67 % | 100 % | 98.31 % |
| External lot (164, noisy, low-resolution) | 93.29 % | 93.23 % | 98.41 % | 95.75 % |
| **Full real-time pipeline**: Lot A, last 15 % of the video (6,868 slot decisions) | 100 % | 100 % | 100 % | 100 % |
| **Full real-time pipeline**: Lot B, last 15 % of the video (4,144 slot decisions) | 100 % | 100 % | 100 % | 100 % |

"Occupied" counts as the *positive* class. Precision = TP ÷ (TP + FP), Recall = TP ÷ (TP + FN).
The CNRPark test images come from **parking spaces the model never saw** (every 3rd space is kept for testing only).

**Real weather: the effect of retraining** (`reports/real_weather_accuracy.png`)

| Real weather | Before stage 3 | Final model |
|---|---|---|
| Sunny (strong shadows, low sun) | 82.3 % | **95.4 %** |
| Overcast | 85.0 % | **98.7 %** |
| Rainy (raindrops on the lens) | 60.9 % | **99.3 %** |

**Simulated conditions** (whole test set with the effect applied to each image):

| Condition | Stage 1 model | Final model |
|---|---|---|
| Normal | 99.69 % | 99.47 % |
| Night / dark | 66.38 % | **96.85 %** |
| Sun glare | 99.44 % | 99.26 % |
| Rain / sensor noise | 96.78 % | 99.16 % |
| Fog / haze | 96.38 % | 96.80 % |
| Motion blur | 99.49 % | 98.86 % |

**Training was done in three stages** (report Step 12, *retraining and tuning*):
1. **Stage 1:** the two video lots plus the external crops (`models/parking_cnn_v1.keras`). It handled darkness poorly.
2. **Stage 2:** fine-tuned with extra simulated night, fog and noise examples (`models/parking_cnn_v2.keras`).
3. **Stage 3:** fine-tuned with **real** sunny, overcast and rainy photos from the CNRPark-EXT dataset. This is the final model, `models/parking_cnn.keras`.

**Speed:** about 11 frames per second for the whole pipeline on a 2-core CPU with no GPU, covering 68 slots per frame. The 90 % target set in the report (Step 11) is met in every test.

The charts are in `reports/`:
- `parking_cnn_confusion_matrix.png`
- `parking_cnn_training_curves.png`
- `parking_cnn_robustness.png`
- `real_weather_accuracy.png`
- `parking_cnn_errors.png` (the images the model got wrong)
- `dataset_analysis.png`
- `hyperparameter_tuning.png`

The raw numbers are in `parking_cnn_metrics.json` and `video_evaluation.json`.

### Honest limitations (useful for the viva)
- Lot A and Lot B test images come from the **same cameras** as their training images, but from a **later part of the video** the model never saw. A brand-new lot needs its slots drawn once (`slot_picker`), and ideally a short fine-tune.
- The real-weather set is small: 36 photos from one camera (1,217 slot images), labelled by hand. **Night** is still only simulated, because no real night photos were available.
- Slots are drawn by hand once per camera. They are not detected automatically.
- To measure performance on a completely unseen lot, run `python -m tools.train --exclude-source lot_b --out models/cross_lot.keras`, then `python -m tools.evaluate --model models/cross_lot.keras --source lot_b --split all`.

---

## 2. Installation (Windows, macOS or Linux)

Use **Python 3.10 – 3.12**.

```bash
cd parking-space-allocation
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## 3. Running it

### Web dashboard (main demo)
```bash
python app.py
```
Open **http://127.0.0.1:5000** in a browser. The dashboard has:
- the live video, with each slot shown in green (vacant), red (occupied) or blue (allocated)
- counters for total, vacant, occupied, occupancy % and frames per second
- an **"Allocate nearest vacant space"** button. It reserves the closest free slot to the entrance for 120 s and draws an arrow to it. The reservation is cleared automatically once a car parks there.
- a live slot map, an occupancy-history chart and a list of recent changes (all stored in the SQLite file `parking.db`)
- the model's accuracy, precision, recall and F1, its confusion matrix and training curves
- an upload box where you can test the CNN on your own photo of one slot or a whole lot

Use the drop-down at the top right to switch between the three demo lots:
- **Lot A:** shopping-centre video, 68 slots
- **Lot B:** office-complex video, 56 slots
- **Lot C:** the real CNRPark-EXT camera, 34 slots. It shows the sunny, overcast and rainy photos one after another, so you can demonstrate the system in real weather

**Use a webcam or a real CCTV camera:**
```bash
python app.py --source lot_a=0                                   # webcam 0
python app.py --source lot_a=rtsp://user:pass@192.168.1.64/stream
```
(The slot layout must match the camera view; see section 5.)

### Without a browser (OpenCV window)
```bash
python -m tools.detect --lot config/lot_a.json                  # demo video
python -m tools.detect --lot config/lot_b.json --source 0       # webcam
python -m tools.detect --lot config/lot_b.json --image photo.jpg
python -m tools.detect --lot config/lot_a.json --save out.mp4 --no-window
```
Keys: `a` = allocate a space, `p` = pause, `q` = quit.

Ready-made output videos are in `demo_output/`.

---

## 4. How it works (mapped to the report's methodology)

```
Camera / video ──► Stabiliser ──► Slot segmentation ──► Preprocessing ──► CNN ──► Smoothing ──► Dashboard + DB
 (Step 2)         (phase corr.)     (Step 6)            (Steps 3-5)     (8-9)    (5 frames)     (Steps 13-15)
```

| Report step | Where in the code |
|---|---|
| 1 System initialisation | `app.py` `main()` loads the model, lot configs and database |
| 2 Image acquisition | `LotWorker.run()` in `app.py` (video file, webcam or RTSP) |
| 3–5 Preprocessing: Gaussian filter, CLAHE contrast, resize to 96×48, normalise | `src/preprocessing.py` |
| 6 Parking slot segmentation (perspective-corrected crops) | `src/slots.py` `crop_slot()` |
| (extra) Camera-shake compensation | `src/slots.py` `Stabilizer`, using phase correlation against a reference frame |
| 7 Dataset splitting (split by time: 70 / 15 / 15) | `tools/build_dataset.py` |
| 8 Feature extraction: Conv + ReLU + MaxPool | `src/model.py` |
| 9 Softmax classification | `src/model.py` final `Dense(2, softmax)` |
| 10 Evaluation: confusion matrix, accuracy, precision, recall, F1 | `tools/evaluate.py`, `tools/evaluate_video.py` |
| 11 Accuracy check against the 90 % target | `tools/train.py` (`TARGET_ACCURACY`) |
| 12 Retraining and tuning (lower learning rate, extra-condition data) | `tools/train.py` (`--lr`, `--init`, `--extra-conditions`) |
| 13 Real-time dashboard and central database | `app.py`, `templates/index.html`, `src/database.py` |
| 14 Display of occupied and vacant slots | `ParkingDetector.draw()` and the slot map |
| 15 Continuous operation | the background worker loop in `app.py` |
| Space allocation | `src/allocation.py` (nearest vacant slot to the entrance, with a time-limited reservation) |

### CNN architecture (148 k parameters)
```
Input 48×96×3
 └ Augmentation (training only): flips, shifts, zoom, brightness, contrast
 └ Conv3×3(32)-BN-ReLU → Conv3×3(32)-ReLU → MaxPool
 └ Conv3×3(64)-BN-ReLU → Conv3×3(64)-ReLU → MaxPool
 └ Conv3×3(128)-BN-ReLU → MaxPool
 └ GlobalAveragePooling → Dense(64, ReLU) → Dropout(0.4) → Dense(2, Softmax)
```
Training settings: Adam optimiser (learning rate 1e-3, then 3e-4 for fine-tuning), sparse categorical cross-entropy loss, class weights (because there are many more occupied slots than empty ones), early stopping, and halving the learning rate when progress stalls.

### Dataset
| Source | What it is | Slot images |
|---|---|---|
| Lot A | Overhead video `videos/lot_a.mp4`, 68 slots, 679 frames; labelled by hand, including 3 cars leaving | 15,349 |
| Lot B | Overhead video `videos/lot_b.mp4`, 56 slots, 498 frames | 7,000 |
| External | Ready-cropped slot images from a third lot (`data_external/train_data/`) | 596 |
| CNRPark-EXT camera 1: **sunny** (12 Nov 2015) | 16 photos, hand-labelled (`data_external/cnrpark_sunny/`) | 541 |
| CNRPark-EXT camera 1: **overcast** (16 Nov 2015) | 7 photos, hand-labelled (`data_external/cnrpark_overcast/`) | 234 |
| CNRPark-EXT camera 1: **rainy** (21 Nov 2015) | 13 photos, hand-labelled (`data_external/cnrpark_rainy/`) | 442 |
| **Total** | | **24,162** |

Video frames are split by **time**, not at random, so test images never come from moments that appear in training. CNRPark photos are split by **parking space**: every 3rd space is used only for testing. Each CNRPark folder contains the photos, `camera1.csv` (the official slot boxes) and `labels.json` (the occupied/empty labels made for this project). Frames where a car is only half in or out of a slot are left out (see `config/labels_*.json`).

---

## 5. Using a new parking lot or camera

1. **Draw the slots** (one time per camera):
   ```bash
   python -m tools.slot_picker --source my_video.mp4 --out config/college.json --name "College Parking"
   ```
   Click 4 corners per slot, or press `r` and click 2 corners for rectangles. Press `e` and click to set the entrance, `s` to save, `q` to quit.
2. Run `python app.py`. The new lot appears in the drop-down automatically.
3. *(Optional, gives the best accuracy)* Write a `config/labels_college.json` file like the existing ones, add the lot to `tools/build_dataset.py`, then rebuild and fine-tune:
   ```bash
   python -m tools.build_dataset
   python -m tools.train --init models/parking_cnn.keras --lr 3e-4 --epochs 6
   python -m tools.evaluate
   ```

## 5a. Live Tracking: slots drawn on a white paper

Double-click `run_menu.bat` and choose **2**, or run `python app.py` and select **Live Tracking** at the top right. Then only show the paper to the camera. No button is needed.

1. Draw closed boxes with a **thick black pen** on white A4 paper. Every closed box becomes one slot (S1, S2, S3 ...).
2. Show the paper to the camera. After a few seconds the slots and their status appear.

| In the box | Status |
|---|---|
| nothing | VACANT (green) |
| the written word CAR or BIKE | OCCUPIED (red), Car or Bike |
| a photo or a model of a car or bike | OCCUPIED (red), Car or Bike |
| something else that looks like a vehicle, or a word that cannot be read | OCCUPIED (red), Vehicle (type not sure) |
| empty and reserved in the dashboard | RESERVED (blue) |

- A new drawing is noticed automatically. The same drawing keeps its slot numbers and reservations when it is moved, taken away and shown again. **A different drawing releases the old reservations.**
- When the paper is taken away, the last status is kept.
- Leave a small white gap between a photo and the black lines. The type of a vehicle is recognised best from the side or at a slant, not from straight above.
- **Set up by hand** under the video is optional: it lets you leave out a box, or use the drawing as a plan of the whole camera view.
- **Reservation:** press RESERVE on an empty slot, enter a name and keep the code (needed to cancel from another browser).

| Part | File |
|---|---|
| Paper, lines and slot detection, paper tracking | `src/a4_slots.py` |
| Automatic start, optional set-up by hand | `src/a4_setup.py` |
| Car / bike detector (YOLOX-S, Apache-2.0, trained on COCO) | `src/vehicle.py`, `models/vehicle_yolox_s.onnx` |
| Reads the words CAR / BIKE (CRNN from the OpenCV Zoo, Apache-2.0) | `src/words.py`, `models/text_reader_crnn.onnx` |
| Slot status from detector + words + project CNN + consecutive frames | `src/manual_detector.py` |
| Reservations and saved slots (new tables, old tables unchanged) | `src/database.py` |

Both extra models run inside OpenCV, no extra library is needed. The project CNN has two classes (empty, occupied) and does **not** separate cars and bikes.

Options: `python app.py --a4-source 1` (another camera), `python app.py --strict-vehicles` (do not count things whose type is not sure). Tests: `pip install pytest`, then `python -m pytest tests`.

## 6. Rebuilding everything from scratch
```bash
python -m tools.build_dataset            # ~2 min  -> dataset/ (23k images)
python -m tools.train --extra-conditions 0 --exclude-source cnrpark_sunny cnrpark_overcast cnrpark_rainy   # stage 1 (~35 min on a CPU)
copy models\parking_cnn.keras models\parking_cnn_v1.keras     # Windows  (macOS/Linux: cp)
python -m tools.train --init models/parking_cnn_v1.keras --lr 3e-4 --epochs 6 --oversample-cnrpark 0 --exclude-source cnrpark_sunny cnrpark_overcast cnrpark_rainy   # stage 2 (~13 min)
copy models\parking_cnn.keras models\parking_cnn_v2.keras
python -m tools.train --init models/parking_cnn_v2.keras --lr 3e-4 --epochs 8    # stage 3: + real weather (~22 min)
python -m tools.evaluate                 # test-set metrics and charts
python -m tools.evaluate_video           # full real-time pipeline on the videos
```

## 6a. Data analysis and hyper-parameter tuning
```bash
python -m tools.analyze_dataset   # reports/dataset_attributes.csv (12 attributes + label), dataset_analysis.png
python -m tools.tune              # reports/hyperparameter_tuning.png / .csv  (~20 min)
```
- **Dataset attributes:** each image has 12 attributes plus the output label: image, source, slot_id, frame, time_s, split, mean_brightness, contrast, edge_density, saturation, dark_pixel_ratio and colour_variance. **Edge density** separates empty from occupied best (Cohen's d = 4.5), because cars have many outlines and bare tarmac has few.
- **Tuning:** one hyper-parameter is changed at a time, on a balanced subset with a hard validation set (night, fog and noise copies included):

| Changed | Validation accuracy | Train time |
|---|---|---|
| baseline (lr 1e-3, batch 64, 4 epochs, 32 filters, 3×3) | 93.17 % | 148 s |
| learning rate 3e-3 / **3e-4** | 91.17 % / **97.55 %** | 131 / 136 s |
| batch size 32 / 128 | 93.03 % / 90.79 % | 119 / 122 s |
| epochs 2 / 6 | 91.14 % / 93.17 % | 84 / 216 s |
| base filters 16 / 48 | 95.37 % / 96.54 % | 46 / 189 s |
| kernel size 5×5 | 95.53 % | 176 s |

A lower learning rate helped most, so the final model was fine-tuned at 3e-4.

## 7. Project structure
```
app.py                 Flask web dashboard + API
src/
  preprocessing.py     Gaussian filter, CLAHE, resize, normalise
  slots.py             slot layouts, perspective cropping, camera stabiliser
  model.py             CNN architecture
  detector.py          real-time detector (CNN + smoothing + drawing)
  allocation.py        nearest-vacant-space allocation with reservations
  database.py          SQLite logging (snapshots, events, allocations)
tools/
  slot_picker.py       draw slots for a new camera
  build_dataset.py     create the labelled dataset from videos
  train.py             train / fine-tune the CNN
  evaluate.py          test-set metrics, confusion matrix, robustness test
  evaluate_video.py    full-pipeline accuracy and FPS on video
  analyze_dataset.py   dataset attribute table (12 attributes + label) and data analysis
  tune.py              hyper-parameter tuning (Step 12)
  detect.py            command-line detector (video, webcam, image)
templates/index.html   dashboard page
config/                lot layouts, reference frames, ground-truth labels
models/                parking_cnn.keras (final), parking_cnn_v1.keras (stage 1), parking_cnn_v2.keras (stage 2)
reports/               metrics, charts, dataset analysis, tuning, screenshot (stage1/ = first model)
REQUIREMENTS_CHECKLIST.md  every requirement from the proposal, report and supervisor logs, with evidence
videos/                demo videos for Lot A, Lot B and Lot C (CNRPark real-weather photos)
data_external/         external pre-cropped slot images + CNRPark-EXT sunny/overcast/rainy photos and labels
demo_output/           annotated output videos
```

## 8. API (for a mobile app or other systems)
| Method | URL | Returns |
|---|---|---|
| GET | `/api/lots` | list of lots |
| GET | `/api/status/<lot>` | counts plus status and confidence for every slot |
| POST | `/api/allocate/<lot>` | `{slot, ticket, hold_seconds}`, the nearest vacant space |
| POST | `/api/release/<lot>/<slot>` | cancels a reservation |
| GET | `/api/history/<lot>` | occupancy history and recent changes |
| POST | `/api/classify` (form field `image`) | CNN prediction for one slot photo |
| POST | `/api/analyze/<lot>` (form field `image`) | annotated result for a whole-lot photo |
| GET | `/video_feed/<lot>` | live MJPEG video |

## 9. Data credits
- `videos/lot_a.mp4`: the overhead parking video used in public OpenCV parking-counter tutorials (from github.com/TheODDYSEY/Parking-OpenCv).
- `videos/lot_b.mp4` and `data_external/`: from github.com/djdhairya/car-parking-detection (MIT licence).
- `data_external/cnrpark_*` and `videos/lot_c.mp4`: photos and `camera1.csv` from the **CNRPark-EXT** dataset (http://cnrpark.it), by G. Amato, F. Carrara, F. Falchi, C. Gennaro, C. Meghini and C. Vairo, *"Deep learning for decentralized parking lot occupancy detection"*, Expert Systems with Applications 72, 2017. The occupied/empty labels for these photos were made by hand for this project.
- All other slot layouts, ground-truth labels, the model, training and the application were made for this project.
