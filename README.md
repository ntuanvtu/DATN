# README tong quan + tai lieu bao ve (cap nhat theo code hien tai)

Tai lieu nay duoc viet de bao ve truoc hoi dong, bam sat code dang co trong workspace (khong dua tren ban cu).
Muc tieu:
- Trinh bay ro architecture va luong end-to-end.
- Noi chinh xac file/folder nao dang duoc dung, file nao de benchmark/phu tro.
- Liet ke day du class/function top-level trong engine de tra loi khi bi hoi sau.

## 1) Tong quan architecture

He thong hien co 2 nhom luong chinh:

1. Offline anomaly pipeline (batch/CLI):
- Entry: run_fault_detector2.py -> energy_fault_detector2/main.py
- Core orchestration: energy_fault_detector2/quick_fault_detection.py
- Model logic: energy_fault_detector2/fault_detector.py
- Outputs: results2/<run_folder>/... + fault_detector_model/<model_name>/<timestamp>/...

2. Realtime SCADA operator console:
- UI: app.py (Streamlit, doc InfluxDB)
- Streaming input workers: run_stream_worker.py, stream_engine.py
- Pointwise inference helpers: energy_fault_detector2/scada_runtime.py

## 2) Luong end-to-end (offline) tu CSV den ket qua

Lenh chuan:

```bash
python run_fault_detector2.py "data/CARE_To_Compare/Wind Farm A/datasets/0.csv" --c2c_example
```

### 2.1 Entry + options

- run_fault_detector2.py chi la wrapper import va goi main().
- energy_fault_detector2/main.py:
  - Parse args: csv_data_path, --options, --results_dir, --c2c_example.
  - Tao subfolder ket qua theo ten file/farm (vd WindFarmA_dataset0).
  - Neu --c2c_example: load energy_fault_detector2/c2c_options.yaml.
  - Neu --options: load YAML user truyen.
  - Goi quick_fault_detector(...), sau do luu:
    - prediction_results.save(results_dir)
    - event_meta_data.to_csv(results_dir / "events.csv")

### 2.2 Load data CSV

Trong quick_fault_detection.py:
- read_csv_file():
  - detect_encoding() bang chardet.
  - detect_separator() bang dem ky tu o dong dau.
  - pd.read_csv(...), ep ten cot thanh string.
  - Neu co time_column_name: parse datetime va set index.
- get_sensor_data():
  - Lay cot numeric + cot co the cast numeric.
- get_boolean_feature():
  - Lay cot train/test hoac status va map bool theo mapping.
- load_data():
  - Tach train_data, normal_index, test_data (neu co train_test split).
- load_train_test_data():
  - Co the hop nhat test_data tu 2 nguon:
    - test split ngay trong csv_data_path
    - csv_test_data_path rieng

### 2.3 Chon config + preprocessing + PCA + architecture

Trong select_config():
- Load base config tu energy_fault_detector2/base_config.yaml.
- Inject metadata vao preprocessor config:
  - features_to_exclude
  - angle_features
- Update quantile threshold tu status_label_confidence_percentage.
- Tinh pca_code_size:
  - Lay pca_data = train_data[normal_index] (neu co normal_index)
  - Drop cot >20% NaN
  - Fill NaN bang mean
  - PCA(n_components=0.99) -> n_components_ = pca_code_size

Sau do co 2 nhanh:

1. automatic_optimization = true:
- Chay automatic_hyper_opt() (Optuna, mac dinh 10 trials)
- Tim params cho batch_size, learning_rate, epochs, layers, code_size
- Update vao config train.autoencoder.params

2. automatic_optimization = false:
- Chay preprocess_train_data() de lay input dim sau preprocessing
- Dat heuristic:
  - layers = [max(M,20), max(M/2,10), max(M/4,5)]
  - code_size = pca_code_size
- Update vao config

Luu y quan trong de bao ve:
- c2c_options.yaml hien tai dat automatic_optimization: true.
- Nghia la flow C2C mac dinh dang bat auto tuning.

### 2.4 Train model

Trong FaultDetector.fit():

1. preprocess_train_data():
- Sort index cho x, y.
- Neu config co data_clipping: DataClipper.fit/transform.
- Loc x_normal = x[y==True].
- Fit DataPreprocessor tren x_normal.
- Transform x_normal -> x_prepped.
- Cast ve dtype trong config (mac dinh float32).

2. train_val_split():
- Theo config.data_splitter.
- Voi base_config hien tai: sklearn split validation_split=0.2, shuffle=true, random_state=seed.

3. Autoencoder fit:
- self.autoencoder.fit(x_train, x_val).
- Lay train_recon_error va val_recon_error.

4. Fit score + threshold (_fit_threshold):
- Transform toan bo x qua preprocessor -> x_prepped_all.
- Tinh deviations (reconstruction errors).
- Fit anomaly_score tren normal-only deviations.
- Tinh score.
- Neu fit_on_val=true:
  - Lay cua so tu x_val.index.min() tro di.
  - Tinh lai re_val, scores.
- Fit threshold_selector tren scores + normal_index cua cung index.

5. Save model:
- save_models() ghi 4 thanh phan + config.yaml.

### 2.5 Predict + event + RCA + visualization

Trong quick_fault_detector():
- Predict tren test_data:
  - preprocessor.transform
  - autoencoder.predict
  - get_reconstruction_error
  - anomaly_score.transform
  - threshold_selector.predict
- Gom event bang utils.create_events(..., min_anomaly_length).
- Voi moi event:
  - analyze_event() -> run_root_cause_analysis() -> Arcana
  - tinh mean importances
- generate_output_plots():
  - score test
  - score train
  - learning curve
  - RCA summary + arcana_importances_i.png

### 2.6 Luu output

Trong results2/<run_folder>/:
- predicted_anomalies.csv
- anomaly_scores.csv
- reconstruction_errors.csv
- reconstruction.csv
- events.csv
- results.png
- arcana_importances_*.png (neu co event)

Trong fault_detector_model/<model_name>/<timestamp>/:
- config.yaml
- data_preprocessor/DataPreprocessor.pkl
- autoencoder/<ClassName>.pkl
- anomaly_score/<ClassName>.pkl
- threshold_selector/<ClassName>.pkl

## 3) Realtime architecture (SCADA)

### 3.1 Data ingest

- run_stream_worker.py:
  - Doc 1 dataset CSV demo.
  - Loc cac dong test/prediction neu co cot train_test.
  - Ghi tung row vao InfluxDB measurement telemetry.

- stream_engine.py:
  - Doc 2 dataset song song (turbine A/B), push realtime vao InfluxDB.

### 3.2 Online inference UI

- app.py:
  - Query InfluxDB theo cua so thoi gian gan nhat.
  - Resolve model theo farm+turbine tu fault_detector_model.
  - Khoi tao PointwiseInferenceEngine (scada_runtime).
  - Score tung diem, hien anomaly/alarm/metrics va RCA snapshot.

- scada_runtime.py:
  - parse context event
  - map feature names
  - process_row() de infer tung timestamp

## 4) Settings hien tai dang dung (quan trong cho bao ve)

### 4.1 energy_fault_detector2/base_config.yaml

- data_clipping: 0.001/0.999
- preprocessor steps: column_selector -> low_unique_value_filter -> simple_imputer -> standard_scaler
- autoencoder params default: batch_size=128, epochs=10, lr=0.001, layers=[200,100,50], code_size=20, early_stopping=true
- anomaly_score: rmse
- data_splitter: sklearn, validation_split=0.2, shuffle=true
- threshold_selector: quantile 0.95, fit_on_val=true
- seed: 42
- arcana: alpha=0.5, init_x_bias=recon, num_iter=1000

### 4.2 energy_fault_detector2/c2c_options.yaml

- train_test/status mapping cho CARE-to-Compare
- automatic_optimization: true
- enable_debug_plots: false
- features_to_exclude: [id]

Ket luan:
- Chay --c2c_example hien tai se mac dinh bat auto optimization.

## 5) Folder/file trong repo: cai gi dang dung, cai gi de benchmark/phu tro

### 5.1 Dang dung truc tiep trong luong chinh

- run_fault_detector2.py: wrapper CLI.
- app.py: SCADA operator console realtime.
- run_stream_worker.py, stream_engine.py: data stream vao InfluxDB.
- energy_fault_detector2/*: engine detection + RCA + config + model core.
- run_batch_bc.ps1: batch run nhieu dataset C2C.
- run_care_evaluation.py: tinh CARE score tu ket qua trong results2.

### 5.2 Thu muc du lieu va artifact

- data/CARE_To_Compare: benchmark input.
- demo_streams/: CSV stream demo cho realtime.
- fault_detector_model/: model da train.
- results2/: output chinh cua pipeline.
- results_if/, results_random/: ket qua baseline/thu nghiem so sanh.

### 5.3 File benchmark/phu tro

- run_isolation_forest.py: baseline Isolation Forest.
- run_random_baseline.py: baseline random.
- plot_care_comparison.py: ve bieu do so sanh CARE.
- run.md, PIPELINE_FLOW_OVERALL.md, README.md: tai lieu van hanh/bao ve.

## 6) Inventory day du class/function top-level (engine)

Danh sach duoi day la TOAN BO class/function top-level trong energy_fault_detector2 va energy_fault_detector2/core.

### 6.1 energy_fault_detector2/anomaly_scores.py
- class MahalanobisScore: score dua tren khoang cach Mahalanobis.
- class RMSEScore: score RMSE tren reconstruction error.

### 6.2 energy_fault_detector2/autoencoders.py
- class MultilayerAutoencoder: dense symmetric autoencoder cho tabular.
- class ConditionalAE: autoencoder co conditional features.

### 6.3 energy_fault_detector2/config.py
- class InvalidConfigFile: exception config.
- class BaseConfig: read/validate/update/write config.
- def _validate_early_stopping: validate dependency voi validation split.
- def _parse_timedelta: parse ts_freq.
- class Config: wrapper config chinh + helper properties.
- def _build_preprocessor_steps: build steps list tu config style cu/moi.
- def generate_quickstart_config: tao config mac dinh de khoi dong nhanh.

### 6.4 energy_fault_detector2/data_preprocessing.py
- class LowUniqueValueFilter
- class DuplicateValuesToNan
- class DataClipper
- class CounterDiffTransformer
- class ColumnSelector
- class AngleTransformer
- class DataPreprocessor

Tat ca class tren la transformer/pipeline phuc vu preprocessing.

### 6.5 energy_fault_detector2/data_splitting.py
- class BlockDataSplitter: chia block train/val theo thoi gian.

### 6.6 energy_fault_detector2/evaluation.py
- class CAREScore: tinh metric CARE.
- class Care2CompareDataset: loader benchmark C2C.
- class PreDistDataset: helper loader bo du lieu PreDist.

### 6.7 energy_fault_detector2/fault_detector.py
- class FaultDetector: class detect chinh.

Public methods quan trong:
- preprocess_train_data
- fit
- tune
- predict
- predict_anomaly_score
- predict_anomalies
- run_root_cause_analysis
- _fit_threshold (internal nhung quan trong de explain architecture)

### 6.8 energy_fault_detector2/main.py
- class Options: dataclass options CLI.
- def load_options_from_yaml
- def main

### 6.9 energy_fault_detector2/quick_fault_detection.py
- def select_config
- def update_preprocessor_config
- def update_autoencoder_config
- def update_threshold_config
- def detect_encoding
- def detect_separator
- def read_csv_file
- def get_sensor_data
- def get_boolean_feature
- def apply_boolean_mapping
- def validate_mapping
- def load_data
- def load_train_test_data
- def automatic_hyper_opt
- def generate_output_plots
- def quick_fault_detector
- def analyze_event

### 6.10 energy_fault_detector2/registration.py
- class Registry: dynamic registry class_name <-> class_type.
- def register: shortcut wrapper.

### 6.11 energy_fault_detector2/root_cause_analysis.py
- class Arcana: toi uu bias input de truy vet root cause.
- def calculate_mean_arcana_importances
- def calculate_arcana_importance_time_series

### 6.12 energy_fault_detector2/scada_runtime.py
- class EventContext
- class InferencePoint
- def _read_csv_auto
- def parse_run_name
- def resolve_event_context
- def load_feature_name_map
- def iter_test_rows
- def _pick_metric
- def extract_context_metrics
- def status_from_row
- class PointwiseInferenceEngine

### 6.13 energy_fault_detector2/threshold_selectors.py
- class QuantileThresholdSelector
- class FDRSelector
- class FbetaSelector
- class RegressionNN
- class AdaptiveThresholdSelector

### 6.14 energy_fault_detector2/utils.py
- def create_events
- def calculate_criticality
- def parse_record_id
- def fetch_record
- def list_files
- def download_file
- def safe_extract_zip
- def recursive_safe_extract
- def prepare_output_dir
- def download_zenodo_data
- def plot_learning_curve
- def plot_reconstruction
- def plot_reconstruction_with_model
- def plot_score_with_threshold
- def plot_arcana_mean_importances
- def plot_arcana_losses
- def animate_bias
- def animate_corrected_input
- def plot_arcana_importance_series
- def deprecate_kwargs

### 6.15 energy_fault_detector2/core/anomaly_score.py
- class AnomalyScore: abstract base score.

### 6.16 energy_fault_detector2/core/autoencoder.py
- class Autoencoder: abstract base autoencoder.
- def split_inputs: tach conditional inputs.

### 6.17 energy_fault_detector2/core/data_transformer.py
- class DataTransformer: abstract base transformer.

### 6.18 energy_fault_detector2/core/fault_detection_model.py
- class NoTrainingData
- class FaultDetectionModel: abstract template detector.

### 6.19 energy_fault_detector2/core/fault_detection_result.py
- class FaultDetectionResult
- class ModelMetadata

### 6.20 energy_fault_detector2/core/model_factory.py
- class ModelFactory: instantiate models tu config + registry.

### 6.21 energy_fault_detector2/core/save_load_mixin.py
- class SaveLoadMixin: save/load pickle helper.

### 6.22 energy_fault_detector2/core/threshold_selector.py
- class ThresholdSelector: abstract base threshold.

### 6.23 energy_fault_detector2/core/_logs.py
- def setup_logging

## 7) Cac diem hoi dong hay hoi + cau tra loi nhanh

1. Hoi: He thong dang dung model architecture nao?
- Tra loi: Dense autoencoder doi xung (MultilayerAutoencoder), layers va code_size duoc set dong theo preprocessing dim + PCA, co the Optuna tune neu automatic_optimization=true.

2. Hoi: Tai sao threshold dung quantile?
- Tra loi: Quy dinh nguong anomaly theo tail cua score tren normal behavior, de de giai thich va on dinh cho benchmark C2C.

3. Hoi: Reproducibility lam sao?
- Tra loi: seed trong config, luu config snapshot + 4 model parts moi lan train, output va model path co timestamp.

4. Hoi: Event duoc xac dinh the nao?
- Tra loi: Chuoi timestamp lien tiep co anomaly=True va do dai >= min_anomaly_length.

## 8) Lenh chay nhanh

```bash
python run_fault_detector2.py "data/CARE_To_Compare/Wind Farm A/datasets/0.csv" --c2c_example
```

```bash
streamlit run app.py
```

```bash
python run_care_evaluation.py --results_dir results2
```
