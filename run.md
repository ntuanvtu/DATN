# Run Commands

All commands assume the working directory is `Scratch 2` and the venv is active:

```powershell
cd "d:\Personal Projects\Test\Scratch 2"
& "d:\Personal Projects\Test\.venv\Scripts\Activate.ps1"
```

---

## 1. Run a Single CARE-to-Compare Dataset Manually

Use `--c2c_example` to automatically apply the correct column mappings for CARE-to-Compare CSVs.  
Results are saved to `results2/<WindFarm>_dataset<id>/`.

```bash
# Wind Farm A — dataset 0
python run_fault_detector2.py "data/CARE_To_Compare/Wind Farm A/datasets/0.csv" --c2c_example

# Wind Farm A — dataset 25
python run_fault_detector2.py "data/CARE_To_Compare/Wind Farm A/datasets/25.csv" --c2c_example

# Wind Farm B — dataset 2
python run_fault_detector2.py "data/CARE_To_Compare/Wind Farm B/datasets/2.csv" --c2c_example

# Wind Farm C — dataset 1
python run_fault_detector2.py "data/CARE_To_Compare/Wind Farm C/datasets/1.csv" --c2c_example
```

To save results to a custom directory instead of the default `results2/`:

```bash
python run_fault_detector2.py "data/CARE_To_Compare/Wind Farm A/datasets/0.csv" --c2c_example --results_dir my_output
```

---

## 2. Run All 95 CARE-to-Compare Datasets as a Batch

The batch script covers all Wind Farm A (22), B (15), and C (58) datasets.

```powershell
# Run all datasets (will overwrite existing results)
.\run_batch_bc.ps1

# Skip datasets that already have a results folder
.\run_batch_bc.ps1 -SkipExisting
```

Output goes to `results2/<WindFarm>_dataset<id>/` for each dataset.

---

## 3. Run a Custom (Non-CARE-to-Compare) Dataset

For your own CSV data, provide a YAML options file describing the column structure.

**Step 1 — Create an options YAML** (see `options_T1.yaml` as an example):

```yaml
time_column_name: "Date/Time"
angle_features:
  - "Wind Direction (°)"
features_to_exclude: []
automatic_optimization: false
enable_debug_plots: false
```

The YAML supports a separate test CSV path and train/test column if your data is already split:

```yaml
csv_test_data_path: "data/T1_test.csv"
train_test_column_name: "train_test"
train_test_mapping:
  train: true
  prediction: false
time_column_name: "Date/Time"
status_data_column_name: "status"
status_mapping:
  normal: true
  fault: false
angle_features:
  - "Wind Direction (°)"
features_to_exclude: []
automatic_optimization: false
enable_debug_plots: false
```

**Step 2 — Run:**

```bash
python run_fault_detector2.py "data/T1_train.csv" --options options_T1.yaml
```

Results go to `results2/dataset_T1_train/` (named from the CSV stem).

---

## 4. Run the Streamlit Dashboard

The dashboard has two modes:
- **Run New Analysis** — upload a CSV (and optionally a custom YAML), run the full pipeline in-browser, and view results immediately.
- **Browse Saved Results** — explore any folder already saved in `results2/`.

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

**In-browser usage:**
1. Select **"Run New Analysis"** tab.
2. Upload your CSV file.
3. Choose **"CARE-to-Compare defaults"** or **"Custom YAML"** (upload your options YAML).
4. Set a result subfolder name (default: `streamlit_latest_run`).
5. Click **Run Pipeline** — results are saved to `results2/<subfolder>/`.

To browse a previous run, select **"Browse Saved Results"** and pick a folder from the dropdown.

---

## 5. Test Imports

```bash
python test_energy_fault_detector2.py
```

---

## Notes

- **Simplified package** (`energy_fault_detector2`): 24 Python files, outputs to `results2/`
- `automatic_optimization: false` (default) — uses a fast heuristic architecture `[M, M/2, M/4]`
- `automatic_optimization: true` — runs Optuna (10 trials, ~10× slower) to find the best hyperparameters
- `enable_debug_plots: true` — saves additional training diagnostic plots alongside results

---

## 6. Realtime Architecture (Dashboard-Only UI)

To mimic a production real-time pipeline, run 6 independent processes:

1) **4 SCADA stream workers** write raw telemetry to Influx (`telemetry`) and publish events to Redis Stream, one process per test CSV  
2) **Inference worker** consumes telemetry events from Redis Stream, runs pointwise AI inference, writes outputs to Influx (`ai_inference`, `ai_events`, `ai_rca`)  
3) **Streamlit app** only reads from Influx and visualizes

Prerequisites (new for stream mode):

```powershell
pip install -r requirements.txt
docker compose up -d
```

This starts both `influxdb` and `redis` from `docker-compose.yml`.

### Step A - Start the 4 stream workers (one terminal per CSV)

Open 4 terminals and run one command in each terminal:

```powershell
& "d:/Personal Projects/Showcase/.venv/Scripts/python.exe" run_stream_worker.py --dataset-path "demo_streams/WindFarmC_44_44_test.csv" --farm-name "WindFarmC" --asset-id 44 --interval 1.5 --loop --redis-url "redis://localhost:6379/0" --redis-stream "telemetry_stream"
```

```powershell
& "d:/Personal Projects/Showcase/.venv/Scripts/python.exe" run_stream_worker.py --dataset-path "demo_streams/WindFarmC_50_55_test.csv" --farm-name "WindFarmC" --asset-id 50 --interval 1.5 --loop --redis-url "redis://localhost:6379/0" --redis-stream "telemetry_stream"
```

```powershell
& "d:/Personal Projects/Showcase/.venv/Scripts/python.exe" run_stream_worker.py --dataset-path "demo_streams/WindFarmC_52_43_test.csv" --farm-name "WindFarmC" --asset-id 52 --interval 1.5 --loop --redis-url "redis://localhost:6379/0" --redis-stream "telemetry_stream"
```

```powershell
& "d:/Personal Projects/Showcase/.venv/Scripts/python.exe" run_stream_worker.py --dataset-path "demo_streams/WindFarmC_53_1_test.csv" --farm-name "WindFarmC" --asset-id 53 --interval 1.5 --loop --redis-url "redis://localhost:6379/0" --redis-stream "telemetry_stream"
```

This setup is closer to the actual multi-terminal workflow: each process emits one test stream independently, so the 4 datasets advance concurrently at the system level while each worker still processes records sequentially inside its own process.

### Step B - Run inference worker

```powershell
& "d:/Personal Projects/Showcase/.venv/Scripts/python.exe" run_inference_worker.py --models-dir "model_by_asset" --input-source redis --redis-url "redis://localhost:6379/0" --redis-stream "telemetry_stream" --redis-group "inference_group" --redis-consumer "worker_1" --parallel-workers 2 --min-event-length 18
```

Optional filters:

```powershell
& "d:/Personal Projects/Showcase/.venv/Scripts/python.exe" run_inference_worker.py --models-dir "model_by_asset" --input-source redis --redis-url "redis://localhost:6379/0" --farm-name WindFarmC --asset-id 44 --parallel-workers 2
```

Increase `--parallel-workers` (e.g. 4) if multiple assets are active and CPU/GPU resources allow.

Polling fallback (legacy mode):

```powershell
& "d:/Personal Projects/Showcase/.venv/Scripts/python.exe" run_inference_worker.py --models-dir "model_by_asset" --input-source polling --lookback-seconds 120 --poll-seconds 1.5 --min-event-length 18
```

### Step C - Start dashboard

```powershell
streamlit run app.py
```

In this mode, the app no longer performs model inference on the UI thread. It only queries Influx historian data for rendering and alarms.