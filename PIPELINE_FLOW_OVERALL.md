# PIPELINE FLOW OVERALL

Tai lieu nay mo ta luong OFFLINE hien tai tu luc nhan CSV den khi co:
- output trong `results2/<run_folder>/`
- model duoc luu trong `fault_detector_model/<...>/<timestamp>/`

Lenh mau:

```bash
python run_fault_detector2.py "data/CARE_To_Compare/Wind Farm A/datasets/0.csv" --c2c_example
```

## 1) Flow tong quan

```text
CSV input
  -> run_fault_detector2.py
  -> energy_fault_detector2.main.main()
      -> parse CLI args
      -> load options from --options or --c2c_example
      -> tao results_dir con theo dataset path
      -> neu c2c_example va features list trong options dang trong:
           suy ra angle_features / features_to_exclude tu feature_description.csv
      -> quick_fault_detector(...)
          -> load data
          -> build/update config
          -> train FaultDetector
          -> predict test data
          -> create_events(...)
          -> run ARCANA cho tung event
          -> generate_output_plots(...)
      -> prediction_results.save(results_dir)
      -> events.csv
```

## 2) Luong thuc thi chi tiet

### Stage A - CLI entry va options

File: [energy_fault_detector2/main.py](energy_fault_detector2/main.py)

1. Parse tham so:
- `csv_data_path`
- `--options`
- `--results_dir` (mac dinh `results2`)
- `--c2c_example`

2. Tao ten thu muc output con:
- Neu path co token `Wind Farm` hoac `WindFarm` thi dung mau `WindFarmX_dataset<event_id>`
- Neu khong thi dung `dataset_<stem>`

3. Nap options:
- `--options` -> doc YAML user
- `--c2c_example` -> doc [energy_fault_detector2/c2c_options.yaml](energy_fault_detector2/c2c_options.yaml)
- Neu khong co ca hai -> dung `Options()` voi default

4. Neu chay `--c2c_example` va `features_to_exclude`/`angle_features` dang trong, code suy ra chung tu `feature_description.csv`.

5. Parse them `c2c_wind_farm` va `c2c_dataset_id` tu path de dung trong nhan dien C2C.

6. Goi `quick_fault_detector(...)` voi toan bo options vua load.

### Stage B - Nap data va tach train/test/normal

File: [energy_fault_detector2/quick_fault_detection.py](energy_fault_detector2/quick_fault_detection.py)

Co 2 nhánh:
- C2C branch: dung `Care2CompareDataset.load_and_format_event_dataset(...)`
- Generic branch: dung `load_train_test_data(...)`

1. `read_csv_file(...)`:
- detect encoding bang `chardet`
- detect separator
- doc CSV bang `pandas.read_csv`
- parse time column thanh index neu `time_column_name` duoc truyen

2. `get_sensor_data(...)`:
- giu lai cot numeric
- thu cast cac cot chuoi co the chuyen sang numeric

3. `get_boolean_feature(...)` + mapping:
- `train_test_column_name` -> mask train/test
- `status_data_column_name` -> mask normal/anomaly

4. `load_train_test_data(...)`:
- lay `train_data`, `train_normal_index`, `test_data`
- neu co them `csv_test_data_path` thi concat vao test data
- neu khong co bat ky nguon test nao thi nem exception

5. Voi C2C branch:
- `update_c2c_config(...)` chi update preprocessor-related fields tu feature description
- no khong tao mot RCA config rieng

### Stage C - Config, PCA va autoencoder params

File: [energy_fault_detector2/quick_fault_detection.py](energy_fault_detector2/quick_fault_detection.py)

1. Load [energy_fault_detector2/base_config.yaml](energy_fault_detector2/base_config.yaml) vao `Config`.

2. Update config chinh:
- `features_to_exclude`
- `angle_features`
- threshold quantile bang `status_label_confidence_percentage`

3. Tinh `pca_code_size`:
- chi dung rows normal trong train (`train_data[normal_index]` neu co mask)
- drop cot co hon 20% NaN
- fill NaN con lai bang mean
- chay `PCA(n_components=0.99)` de lay so latent dimension goi y

4. Neu `automatic_optimization = true`:
- chay `automatic_hyper_opt(...)` voi Optuna, `num_trials=10`
- tune `batch_size`, `epochs`, `learning_rate`, `layers`, `code_size`
- objective la validation reconstruction error

5. Neu `automatic_optimization = false`:
- goi `FaultDetector(config).preprocess_train_data(...)` de lay input dimension sau preprocessing
- set `layers` theo heuristic:
  - layer 1: `max(input_dim, 20)`
  - layer 2: `max(input_dim / 2, 10)`
  - layer 3: `max(input_dim / 4, 5)`
- set `code_size = pca_code_size`

6. Cap nhat `config['train']['autoencoder']['params']` va tra ve config da update.

### Stage D - Train detector

File: [energy_fault_detector2/fault_detector.py](energy_fault_detector2/fault_detector.py)

1. `FaultDetector.fit(...)` goi `preprocess_train_data(...)`:
- sort index
- neu co `data_clipping` thi clip train data theo percentile
- loc `x_normal = x[y]`
- fit `DataPreprocessor` tren `x_normal` chi
- transform `x_normal` thanh `x_prepped`

2. `train_val_split(...)` trong [energy_fault_detector2/core/fault_detection_model.py](energy_fault_detector2/core/fault_detection_model.py):
- neu `train.data_splitter.type = sklearn` thi dung `train_test_split`
- voi `base_config.yaml` hien tai: `validation_split = 0.25`, `shuffle = true`
- tuc la train/val split hien tai la 75/25, khong phai 80/20

3. `autoencoder.fit(...)`:
- train tren `x_train`
- validate tren `x_val`
- luu `train_recon_error` va `val_recon_error`

4. `_fit_threshold(...)`:
- transform toan bo `x` thanh `x_prepped_all`
- tinh reconstruction error tren toan bo train data
- fit `anomaly_score` chi tren deviations cua normal rows
- neu `fit_on_val = true`, threshold co the fit tren validation window
- neu threshold selector la `AdaptiveThresholdSelector` thi no nhan them `scaled_ae_input`, `anomaly_score`, `normal_index`

5. `save_models(...)`:
- luu `data_preprocessor`
- luu `autoencoder`
- luu `threshold_selector`
- luu `anomaly_score`
- luu `config.yaml`

Luu y ve duong dan model:
- neu `model_name` duoc truyen vao `quick_fault_detector(...)` thi path la `fault_detector_model/<model_name>/<timestamp>/`
- neu chay qua CLI hien tai trong [energy_fault_detector2/main.py](energy_fault_detector2/main.py) thi `model_name` khong duoc truyen, nen model thuong nam trong `fault_detector_model/<timestamp>/`

### Stage E - Predict va tao events

1. `prediction_results = anomaly_detector.predict(sensor_data=test_data, root_cause_analysis=False)`

2. `predict(...)`:
- transform test data bang preprocessor da fit
- autoencoder reconstruct
- tinh reconstruction error
- transform sang anomaly score
- threshold selector tra ve `predicted_anomalies`
- `root_cause_analysis=False` trong luong nay nen khong chay RCA ngay luc predict

3. `create_events(...)`:
- group cac timestamp co `anomaly=True` lien tiep
- loai cac event ngan hon `min_anomaly_length`
- tra ve `event_meta_data` va `event_data_list`

### Stage F - Root cause analysis (ARCANA)

1. Cho moi event, `analyze_event(...)` goi:
- `anomaly_detector.run_root_cause_analysis(sensor_data=event_data, track_losses=enable_debug_plots)`

2. `run_root_cause_analysis(...)` trong [energy_fault_detector2/fault_detector.py](energy_fault_detector2/fault_detector.py):
- transform event data bang preprocessor da train
- neu config co `root_cause_analysis` thi tao `Arcana(model=self.autoencoder, **self.config.arcana_params)`
- neu khong co thi dung `Arcana(model=self.autoencoder)` voi default params

3. `Arcana.find_arcana_bias(...)`:
- chay gradient optimization de tim bias giai thich reconstruction error
- co the track `losses` va `bias` neu `enable_debug_plots = true`

4. `calculate_mean_arcana_importances(...)`:
- tinh mean importance theo feature tu bias data cua event

Y nghia cua config RCA:
- `c2c_options.yaml` hien khong co `root_cause_analysis`
- dieu do khong sao, vi luong hien tai van chay ARCANA bang default params
- neu muon tinh chinh RCA, them block `root_cause_analysis` vao config YAML user hoac config model da luu

### Stage G - Visualization va save

1. `generate_output_plots(...)`:
- plot anomaly score cua prediction data + threshold
- plot anomaly score cua training data + threshold
- plot learning curve
- neu co event thi plot RCA summary va luu `arcana_importances_<i>.png`

2. `prediction_results.save(results_dir)` luu:
- `predicted_anomalies.csv`
- `anomaly_scores.csv`
- `reconstruction_errors.csv`
- `reconstruction.csv`

3. `event_meta_data.to_csv(...)` luu `events.csv`

4. `results.png` va `arcana_importances_*.png` duoc luu vao cung `results_dir`

## 3) Cau truc artifact cu the

### 3.1 Output trong `results2`

```text
results2/<run_folder>/
  predicted_anomalies.csv
  anomaly_scores.csv
  reconstruction_errors.csv
  reconstruction.csv
  events.csv
  results.png
  arcana_importances_0.png
  arcana_importances_1.png
  ...
```

### 3.2 Model trong `fault_detector_model`

Khi save model, `FaultDetector.save_models(...)` tao format:

```text
fault_detector_model/<model_name-or-timestamp>/<YYYYMMDD_HHMMSS>/
  config.yaml
  data_preprocessor/DataPreprocessor.pkl
  autoencoder/<AutoencoderClass>.pkl
  anomaly_score/<ScoreClass>.pkl
  threshold_selector/<ThresholdClass>.pkl
```

Neu khong truyen `model_name`, thu muc cap tren se la timestamp root do `save_models()` tu them.

## 4) Tra loi nhanh cho cau hoi ve RCA config

1. Khong co RCA config rieng trong `c2c_options.yaml` la khong sao.

2. RCA dang lay params tu `Config.arcana_params` neu block `root_cause_analysis` co ton tai trong config.

3. Neu khong co block do, `Arcana` van chay bang default parameters.

4. Nghia la cai can luu y khong phai la "thieu config" ma la "co muon tinh chinh RCA hay khong".

## 5) Tom tat nhung thay doi so voi ban mo ta cu

- Chinh lai luong C2C: `main.py` co the suy ra `angle_features` va `features_to_exclude` tu `feature_description.csv` khi options dang trong.
- Chinh lai artifact path: CLI hien tai khong truyen `model_name`, nen model thuong duoc luu theo `fault_detector_model/<timestamp>/`.
- Chinh lai train/val split: `base_config.yaml` dang dung `validation_split: 0.25`, nen split thuc te la 75/25.
- Bo sung ro rang ve RCA: khong co config RCA rieng trong `c2c_options.yaml`, ARCANA se dung default neu khong co `root_cause_analysis` trong config.
- Chinh lai mo ta `automatic_optimization`: `c2c_options.yaml` hien tai dang de `false`, nen `--c2c_example` khong con tu dong Optuna tuning neu khong sua YAML.
