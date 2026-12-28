# Requirements Checklist: Parking Space Allocation using CNN and Computer Vision

Every requirement in the three source documents, and where the system meets it.

**Sources**
- **[P]** Project Title Registration Form (29 April 2026)
- **[R]** FYP-I Report (22 June 2026)
- **[L]** Supervisor meeting log sheets, report pages 47–60

**Status key**
- ✅ Met and tested
- ⚠️ Partly met (the reason is given)
- 📝 Not software: something you still need to write or prepare yourself

---

## 1. Deliverables [P]

| # | Requirement | Status | Evidence |
|---|---|---|---|
| D1 | A trained CNN model for detecting parking occupancy | ✅ | `models/parking_cnn.keras`, 99.47 % accuracy on 3,934 held-out test images |
| D2 | Real-time parking detection using video/image input | ✅ | `app.py` and `tools/detect.py` accept a video file, a still image, a webcam (`--source 0`) or a CCTV RTSP stream. Speed is about 11 fps for 68 slots on a CPU |
| D3 | Web-based or desktop user interface showing available slots | ✅ | Both. The web dashboard is `app.py` + `templates/index.html`; the desktop window is `tools/detect.py` |
| D4 | Source code (Python, OpenCV, CNN model) | ✅ | `src/`, `tools/`, `app.py` |
| D5 | Project report / documentation | ⚠️ 📝 | Technical documentation is done (`README.md`, this checklist). The FYP-II report itself still has to be written |
| D6 | Presentation (PPT) and demonstration | ⚠️ 📝 | The demonstration is ready: the live dashboard plus `demo_output/*.mp4`. The PPT has not been made yet |

## 2. Hardware and software [P]

| Requirement | Status | Evidence |
|---|---|---|
| Computer / laptop, at least 8 GB RAM | ✅ | Runs on CPU only, no GPU needed. Tested on a 2-core machine with 7 GB RAM |
| Webcam or CCTV camera for real-time input | ⚠️ | Supported in code (`--source lot_a=0` or `rtsp://…`), but not yet tested with a physical camera. **Test it on your laptop before the viva** |
| Storage for dataset and model | ✅ | Project is about 35 MB; the generated dataset adds about 95 MB |
| Python 3.x | ✅ | Python 3.10 – 3.13 |
| OpenCV | ✅ | Video input, slot cropping, Gaussian filter, CLAHE, drawing |
| AI/ML framework (TensorFlow / Keras / PyTorch) | ✅ | TensorFlow / Keras |
| VS Code or PyCharm | ✅ | Plain Python project; opens in either |
| HTML, CSS, JavaScript (optional) | ✅ | `templates/index.html` |
| Flask / Django backend (optional) | ✅ | Flask (`app.py`) with a REST API |

## 3. Project objectives [R §2]

| Objective | Status | Evidence |
|---|---|---|
| O1: Develop a Parking Space Allocation System using CNN and Computer Vision for detecting occupied and vacant slots | ✅ | The whole system, including nearest-slot allocation (`src/allocation.py`) |
| O2: Evaluate the performance and accuracy of the system in real-time parking environments | ⚠️ | **Done:** `tools/evaluate_video.py` runs the full real-time pipeline on the held-out part of both videos and scores 100 % on 11,012 slot decisions at about 11 fps. Real CCTV photos in sun, overcast and rain (CNRPark-EXT) score 95–99 %. `tools/evaluate.py` gives accuracy, precision, recall, F1 and the confusion matrix. **Not yet done:** a test on a live camera at a real site. The video evaluation is the closest equivalent available here |

## 4. Scope of the study [R §3.2]

| Scope item | Status | Evidence |
|---|---|---|
| Camera-based image processing to detect parking slots | ✅ | `src/slots.py`: perspective-corrected slot cropping and a camera-shake stabiliser |
| CNN classifies each space as occupied or empty | ✅ | `src/model.py`, softmax output |
| Live camera feeds for real-time monitoring | ✅ / ⚠️ | Supported. Demonstrated with recorded drone video and real CCTV photos (Lot C); see the webcam note above |
| Help drivers find a space before or while entering | ✅ | "Allocate nearest vacant space" button and `/api/allocate` (usable from a mobile app). A blue arrow on the video shows the way |
| Reduce congestion from cars searching for parking | ⚠️ | Supported by the allocation feature. It cannot be measured without a real deployment |
| Improve utilisation and management of parking spaces | ✅ | Occupancy %, history chart and slot-change log, all stored in the database (`parking.db`) |
| More automatic and intelligent than manual supervision | ✅ | Fully automatic once the slots are drawn |

## 5. Methodology: block diagram [R §5.1]

| Block | Status | Evidence |
|---|---|---|
| Data collection: frames extracted at regular intervals, resized, normalised | ✅ | `tools/build_dataset.py` (every 3rd/4th frame); `src/preprocessing.py` |
| Dataset with occupied/vacant spaces under different lighting and weather | ✅ | 24,162 images from 4 parking lots. **Real** sunny, overcast and rainy photos come from CNRPark-EXT camera 1, hand-labelled. Test accuracy on parking spaces never seen in training: 95.4 % sunny, 98.7 % overcast, 99.3 % rainy (`reports/real_weather_accuracy.png`). Night is simulated (96.9 %) because no real night photos were available |
| Parking slot detection from predefined coordinates | ✅ | `config/lot_*.json`; `tools/slot_picker.py` for new cameras |
| CNN: convolution, ReLU, pooling | ✅ | `src/model.py` |
| Softmax occupied/vacant classification | ✅ | Final `Dense(2, softmax)` layer |
| Performance evaluation: confusion matrix, accuracy, precision, recall, F1 | ✅ | `reports/parking_cnn_confusion_matrix.png`, `reports/parking_cnn_metrics.json` |
| Parking availability display (real-time dashboard) | ✅ | `app.py` |

## 6. Methodology: flowchart steps 1–15 [R §5.2]

| Step | Status | Where |
|---|---|---|
| 1 System initialisation (model, slot coordinates, camera, database) | ✅ | `app.py` `main()` |
| 2 Parking image acquisition (frame extraction from live stream) | ✅ | `LotWorker.run()` |
| 3 Image preprocessing (standard format, brightness adjustment) | ✅ | `src/preprocessing.py` |
| 4 Noise removal (Gaussian filter) and image enhancement | ✅ | `denoise()` and `enhance_contrast()` (CLAHE) |
| 5 Resizing and normalisation | ✅ | `resize()` to 96×48 pixels, then values scaled to 0–1 |
| 6 Parking slot segmentation by predefined coordinates | ✅ | `crop_slot()` |
| 7 Dataset splitting (shuffle, train/test) | ✅ ⚠️ | Split 70 / 15 / 15 into train / validation / test. **Difference from the report:** videos are split **by time** and CNRPark photos **by parking space**, not randomly, because neighbouring frames are nearly identical and a random split would inflate accuracy. Training data is still shuffled. *Suggest updating the report text to match* |
| 8 Feature extraction (convolution, ReLU, max pooling) | ✅ | `src/model.py` |
| 9 Softmax classification | ✅ | `src/model.py` |
| 10 Performance evaluation (confusion matrix, accuracy, precision, recall, F1) | ✅ | `tools/evaluate.py` |
| 11 Accuracy check against the 90 % threshold | ✅ | `tools/train.py` `TARGET_ACCURACY = 0.90`. Achieved 99.47 % |
| 12 Retraining and tuning (learning rate, batch size, epochs, filters, kernel size, backpropagation) | ✅ | `tools/tune.py` tests all five, one at a time (`reports/hyperparameter_tuning.png` and `.csv`). Best: learning rate 0.0003 (97.55 % vs 93.17 % baseline on a deliberately hard validation set), which is the rate used for the final stage-2 fine-tune. 16 filters reached 95.37 % with 4× fewer parameters and 3× faster training. `tools/train.py` also retrains automatically with a lower learning rate if below target. Stage 2 fine-tuning raised night accuracy from 66 % to 99 % |
| 13 Real-time dashboard plus a central database | ✅ | `app.py`, SQLite `parking.db` (`src/database.py`). The dashboard refreshes every second |
| 14 Display of occupied and vacant slots with different indicators | ✅ | Green, red and blue on the video and on the slot map |
| 15 Continuous operation loop | ✅ | Background worker per lot; demo videos loop forever |

## 7. Expected results [R §6]

| Expected result | Status | Evidence |
|---|---|---|
| Accurate detection of parking spaces | ✅ | 99.47 % on the test set; 100 % for the full pipeline on held-out video; 95–99 % in real sun, overcast and rain |
| Real-time availability monitoring for drivers and administrators | ✅ | Dashboard and REST API |
| CNN with about 90 % or higher accuracy, checked with accuracy, precision, recall and F1 | ✅ | Accuracy 99.47 %, precision 99.62 %, recall 99.71 %, F1 99.67 % |
| Efficient allocation and visualisation | ✅ | Nearest-to-entrance allocation with a 120 s reservation; slot map |
| Reduced congestion and better utilisation | ⚠️ | Provided by the design; needs a real deployment to measure |

## 8. Supervisor meeting logs [L]

| Meeting | Requirement / action | Status | Evidence |
|---|---|---|---|
| 1 (21 May) | Finalise algorithm and dataset | ✅ | CNN; 4-lot dataset of 24,162 images, including real-weather CNRPark-EXT photos |
| 2 | Research methodology with functions and algorithms | ✅ | `README.md` §4 maps every report step to the function that implements it |
| 2 | Detailed numeric calculations and equations for each step | 📝 | Report task. The code implements Eq. (iii) accuracy, (vi) precision and (vii) recall **correctly** (`tools/evaluate.py` `metrics()`). The report's Eq. (vi), (vii), (ix) and (xiii) are written upside down and need fixing |
| 3 (22 June) | **Dataset must have an output** | ✅ | `label` column (occupied / empty) in `reports/dataset_attributes.csv` |
| 3 | **Algorithm matching** | ✅ | The implementation matches the report: CNN with Conv–ReLU–MaxPool–Softmax, Gaussian filter, normalisation, slot coordinates |
| 3 | **Input attributes must be more than 5** | ✅ | 12 attributes per image: image, source, slot_id, frame, time_s, split, mean_brightness, contrast, edge_density, saturation, dark_pixel_ratio, colour_variance, plus the output label. The CNN itself uses all 13,824 pixel values (48×96×3) |
| 4–7 | Scope, literature review, Gantt chart, milestones, report format | 📝 | Report tasks, done in FYP-I |
| 8 (25 June) | **Accessed data in URL** | ✅ | Data sources and their URLs are listed in `README.md` §9 |
| 8 | **Complete data analysis** | ✅ | `tools/analyze_dataset.py` produces `reports/dataset_analysis.png` and `reports/dataset_summary.json`: class balance, per-lot counts, feature distributions, correlation, feature separation |
| 8 | Finalise poster presentation | 📝 | Done in FYP-I (report appendix page 46) |

## 9. Milestones [R §7.2]

| Milestone | Status |
|---|---|
| M4 Parking dataset collection and preparation | ✅ |
| M5 Research methodology design | ✅ (in the report) |
| M6 CNN model development and training | ✅ |
| M7 Report writing and documentation | ⚠️ Technical docs done; FYP-II report still to write 📝 |
| M8 Presentation, demonstration and viva | ⚠️ Demo ready; PPT still to prepare 📝 |

---

## 10. Things to fix or do outside the code

1. **Title consistency.** The registration form, log sheets and report cover say *"Parking Space Allocation **System Using** CNN and Computer Vision"*. Your final title is *"Parking Space Allocation **using** CNN and Computer Vision"*, which matches the poster. The software and documentation now use the final title; update the report cover, declarations and abstract to match.
2. **Formula errors in the FYP-I report:**
   - Eq. (vi) should be Precision = TP ÷ (TP + FP)
   - Eq. (vii) should be Recall = TP ÷ (TP + FN)
   - Eq. (ix) should be Accuracy = Correct ÷ Total × 100
   - Eq. (xiii) should be (TP + TN) ÷ (TP + TN + FP + FN) × 100
3. **Step 7 wording.** Change "randomly shuffles and divides" to "divides by time for videos and by parking space for photos (70/15/15), and shuffles the training set", and give the reason (it avoids near-duplicate frames leaking into the test set).
4. **Real weather data: done.** CNRPark-EXT sunny, overcast and rainy photos were added (stage 3 training). Mention in the report that night is still simulated.
5. **Physical camera test.** Run `python app.py --source lot_a=0` with a webcam once before the viva.
6. **Write the FYP-II report and PPT.** All the figures you need are already in `reports/`.
