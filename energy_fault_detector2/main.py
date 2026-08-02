# """Quick energy fault detector CLI tool, to try out the EnergyFaultDetector model on a specific dataset."""

# import argparse
# import logging
# import yaml
# from pathlib import Path
# from dataclasses import dataclass, field
# from typing import List, Optional

# logger = logging.getLogger('energy_fault_detector')
# here = Path(__file__).resolve().parent


# @dataclass
# class Options:
#     csv_test_data_path: Optional[str | Path] = None
#     train_test_column_name: Optional[str] = None
#     train_test_mapping: Optional[dict] = None
#     time_column_name: Optional[str] = None
#     status_data_column_name: Optional[str] = None
#     status_mapping: Optional[dict] = None
#     status_label_confidence_percentage: float = 0.95
#     min_anomaly_length: int = 18
#     features_to_exclude: List[str] = field(default_factory=list)
#     angle_features: List[str] = field(default_factory=list)
#     automatic_optimization: bool = True
#     enable_debug_plots: bool = False


# def load_options_from_yaml(file_path: str | Path) -> Options:
#     """Load options from a YAML file and return an Options dataclass."""
#     with open(file_path, 'r') as file:
#         options_dict = yaml.safe_load(file)
#         return Options(**options_dict)


# def main():
#     parser = argparse.ArgumentParser(
#         description='''
#         Quick Fault Detection Tool for Energy Systems. This tool analyzes provided data using an
#         autoencoder-based approach to identify anomalies based on learned normal behavior.
#         Anomalies are then aggregated into events for further analysis.

#         Required Arguments:
#         - csv_data_path: Path to a CSV file containing training data.

#         Optional Arguments (via YAML file):
#         - options: Path to a YAML file containing additional options.

#         Example YAML file structure:
#             csv_test_data_path: "path/to/test_data.csv"
#             train_test_column_name: "train_test"      # true = training data
#             train_test_mapping:
#                 train: true
#                 test: false
#             time_column_name: "timestamp"
#             status_data_column_name: "status"         # true = normal behaviour
#             status_mapping: 
#                 production: true
#                 service: false
#                 error: false
#             status_label_confidence_percentage: 0.95  # contamination level
#             min_anomaly_length: 18
#             features_to_exclude: 
#               - do_not_use_this_feature_1
#               - do_not_use_this_feature_2
#             angle_features:
#               - angle1
#               - angle2
#             automatic_optimization: true
#             enable_debug_plots: false
#         ''',

#         formatter_class=argparse.RawTextHelpFormatter
#     )

#     parser.add_argument(
#         'csv_data_path',
#         type=Path,
#         help='Path to a CSV file containing training data.'
#     )
#     parser.add_argument(
#         '--options',
#         type=Path,
#         help='Path to a YAML file containing additional options.',
#         default=None,
#         required=False,
#     )
#     parser.add_argument(
#         '--results_dir',
#         type=Path,
#         help='Path to a directory where results will be saved.',
#         default='results2'
#     )
#     parser.add_argument(
#         '--c2c_example',
#         action='store_true',
#         help='Whether to use default settings for a CARE2Compare dataset.',
#     )

#     args = parser.parse_args()
#     logger.info(f"CSV Data Path: {args.csv_data_path}")

#     if args.c2c_example:
#         logger.info("Using default settings for CARE2Compare dataset.")
#     else:
#         logger.info(f"Options YAML: {args.options}")

#     # Auto-create subfolder based on dataset path
#     csv_path = Path(args.csv_data_path)
#     dataset_name = csv_path.stem  # e.g., "1" from "1.csv"
    
#     # Try to extract wind farm name from path
#     path_parts = csv_path.parts
#     wind_farm_name = None
#     for i, part in enumerate(path_parts):
#         if 'wind farm' in part.lower() or 'windfarm' in part.lower():
#             # Clean up name: "Wind Farm C" -> "WindFarmC"
#             wind_farm_name = part.replace(' ', '').replace('Farm', 'Farm')
#             break
    
#     # Create descriptive subfolder name
#     if wind_farm_name:
#         subfolder_name = f"{wind_farm_name}_dataset{dataset_name}"
        
#         # Try to extract asset_id from event_info.csv for model name
#         asset_id = "UnknownAsset"
#         event_info_path = csv_path.parent.parent / "event_info.csv"
#         if event_info_path.exists():
#             import pandas as pd
#             try:
#                 info = pd.read_csv(event_info_path, sep=None, engine="python")
#                 if "event_id" in info.columns:
#                     row = info[pd.to_numeric(info["event_id"], errors="coerce") == int(dataset_name)]
#                     if not row.empty:
#                         for asset_col in ["asset_id", "asset"]:
#                             if asset_col in row.columns:
#                                 val = row.iloc[0][asset_col]
#                                 if pd.notna(val):
#                                     asset_id = int(val)
#                                     break
#             except Exception as e:
#                 logger.warning(f"Could not parse event_info.csv for asset_id: {e}")

#         # Update naming convention to: [WindFarm]_[AssetID]_[Event]
#         model_name = f"{wind_farm_name}_{asset_id}_{dataset_name}"
#     else:
#         subfolder_name = f"dataset_{dataset_name}"
#         model_name = f"dataset_{dataset_name}"
    
#     # Update results directory to include subfolder
#     args.results_dir = args.results_dir / subfolder_name
    
#     logger.info(f"Results Directory: {args.results_dir}")
#     args.results_dir.mkdir(parents=True, exist_ok=True)

#     options = Options()  # Initialize with default values
#     if args.options:
#         options = load_options_from_yaml(args.options)
#     elif args.c2c_example:
#         options = load_options_from_yaml(here / 'c2c_options.yaml')

#     print(options)

#     # Call the quick_fault_detector function with parsed arguments
#     try:
#         from .quick_fault_detection import quick_fault_detector
#         prediction_results, event_meta_data, *_ = quick_fault_detector(
#             csv_data_path=args.csv_data_path,
#             csv_test_data_path=options.csv_test_data_path,
#             train_test_column_name=options.train_test_column_name,
#             train_test_mapping=options.train_test_mapping,
#             time_column_name=options.time_column_name,
#             status_data_column_name=options.status_data_column_name,
#             status_mapping=options.status_mapping,
#             status_label_confidence_percentage=options.status_label_confidence_percentage,
#             features_to_exclude=options.features_to_exclude,
#             angle_features=options.angle_features,
#             automatic_optimization=options.automatic_optimization,
#             enable_debug_plots=options.enable_debug_plots,
#             min_anomaly_length=options.min_anomaly_length,
#             save_dir=args.results_dir,
#             model_name=model_name,
#         )
#         logger.info(f'Fault detection completed. Results are saved in the directory "{args.results_dir}".')
#         prediction_results.save(args.results_dir)
#         event_meta_data.to_csv(args.results_dir / 'events.csv', index=False)

#     except Exception as e:
#         logger.error(f'An error occurred: {e}')
#         raise


# if __name__ == '__main__':
#     main()

"""Quick energy fault detector CLI tool, to try out the EnergyFaultDetector model on a specific dataset."""

import argparse
import logging
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

logger = logging.getLogger('energy_fault_detector')
here = Path(__file__).resolve().parent


@dataclass
class Options:
    csv_test_data_path: Optional[str | Path] = None
    train_test_column_name: Optional[str] = None
    train_test_mapping: Optional[dict] = None
    time_column_name: Optional[str] = None
    status_data_column_name: Optional[str] = None
    status_mapping: Optional[dict] = None
    status_label_confidence_percentage: float = 0.95
    min_anomaly_length: int = 18
    features_to_exclude: List[str] = field(default_factory=list)
    angle_features: List[str] = field(default_factory=list)
    automatic_optimization: bool = True
    enable_debug_plots: bool = False


def load_options_from_yaml(file_path: str | Path) -> Options:
    """Load options from a YAML file and return an Options dataclass."""
    with open(file_path, 'r') as file:
        options_dict = yaml.safe_load(file)
        return Options(**options_dict)


def get_c2c_feature_lists(csv_data_path: str | Path) -> tuple[list[str], list[str]]:
    """Build angle and exclusion feature lists from CARE2Compare feature descriptions.

    Uses the same naming logic as the Quick Fault Detection notebook example.
    """
    csv_data_path = Path(csv_data_path)
    feature_description_path = csv_data_path.parent.parent / 'feature_description.csv'
    if not feature_description_path.exists():
        raise FileNotFoundError(
            f'Could not find feature description file at "{feature_description_path}". '
            'Expected CARE2Compare layout with Wind Farm X/feature_description.csv.'
        )

    feature_descriptions = pd.read_csv(feature_description_path, sep=';')
    col_suffix = {
        'average': 'avg',
        'minimum': 'min',
        'maximum': 'max',
        'std_dev': 'std'
    }

    def get_columns(feature_description_selection: pd.DataFrame) -> list[str]:
        columns: list[str] = []
        for _, row in feature_description_selection.iterrows():
            if row.statistics_type == 'average':
                # In this case the column can be either sensor_i or sensor_i_avg, so we add both.
                columns.append(row.sensor_name)
            for stat in row.statistics_type.split(','):
                columns.append(f'{row.sensor_name}_{col_suffix[stat]}')
        return columns

    def get_min_max_std_columns(feature_description_selection: pd.DataFrame) -> list[str]:
        columns: list[str] = []
        for _, row in feature_description_selection.iterrows():
            for stat in row.statistics_type.split(','):
                if stat != 'average':
                    columns.append(f'{row.sensor_name}_{col_suffix[stat]}')
        return columns

    angles = feature_descriptions.loc[feature_descriptions['is_angle']]
    to_exclude = feature_descriptions.loc[feature_descriptions['is_counter']]
    angle_columns = get_columns(angles)
    exclude_columns = get_columns(to_exclude)
    exclude_columns += get_min_max_std_columns(feature_descriptions)
    exclude_columns.append('id')
    return angle_columns, exclude_columns


def get_results_subfolder_name(csv_data_path: str | Path) -> str:
    """Create a deterministic per-run folder name from dataset path.

    Preferred format for CARE2Compare datasets: WindFarmA_dataset0
    Fallback format: dataset_<stem>
    """
    csv_path = Path(csv_data_path)
    dataset_name = csv_path.stem

    wind_farm_name: str | None = None
    for part in csv_path.parts:
        part_lower = part.lower()
        if 'wind farm' in part_lower or 'windfarm' in part_lower:
            wind_farm_name = part.replace(' ', '')
            break

    if wind_farm_name:
        return f'{wind_farm_name}_dataset{dataset_name}'
    return f'dataset_{dataset_name}'


def main():
    parser = argparse.ArgumentParser(
        description='''
        Quick Fault Detection Tool for Energy Systems. This tool analyzes provided data using an
        autoencoder-based approach to identify anomalies based on learned normal behavior.
        Anomalies are then aggregated into events for further analysis.

        Required Arguments:
        - csv_data_path: Path to a CSV file containing training data.

        Optional Arguments (via YAML file):
        - options: Path to a YAML file containing additional options.

        Example YAML file structure:
            csv_test_data_path: "path/to/test_data.csv"
            train_test_column_name: "train_test"      # true = training data
            train_test_mapping:
                train: true
                test: false
            time_column_name: "timestamp"
            status_data_column_name: "status"         # true = normal behaviour
            status_mapping: 
                production: true
                service: false
                error: false
            status_label_confidence_percentage: 0.95  # contamination level
            min_anomaly_length: 18
            features_to_exclude: 
              - do_not_use_this_feature_1
              - do_not_use_this_feature_2
            angle_features:
              - angle1
              - angle2
            automatic_optimization: true
            enable_debug_plots: false
        ''',

        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        'csv_data_path',
        type=Path,
        help='Path to a CSV file containing training data.'
    )
    parser.add_argument(
        '--options',
        type=Path,
        help='Path to a YAML file containing additional options.',
        default=None,
        required=False,
    )
    parser.add_argument(
        '--results_dir',
        type=Path,
        help='Path to a directory where results will be saved.',
        default='results2'
    )
    parser.add_argument(
        '--c2c_example',
        action='store_true',
        help='Whether to use default settings for a CARE2Compare dataset.',
    )

    args = parser.parse_args()
    logger.info(f"CSV Data Path: {args.csv_data_path}")

    if args.c2c_example:
        logger.info("Using default settings for CARE2Compare dataset.")
    else:
        logger.info(f"Options YAML: {args.options}")

    results_root = args.results_dir
    subfolder_name = get_results_subfolder_name(args.csv_data_path)
    args.results_dir = results_root / subfolder_name
    logger.info(f"Results Directory: {args.results_dir}")
    args.results_dir.mkdir(parents=True, exist_ok=True)

    options = Options()  # Initialize with default values
    if args.options:
        options = load_options_from_yaml(args.options)
    elif args.c2c_example:
        options = load_options_from_yaml(here / 'c2c_options.yaml')

    if args.c2c_example and not options.angle_features and not options.features_to_exclude:
        logger.info('Inferring angle_features and features_to_exclude from CARE2Compare feature descriptions.')
        options.angle_features, options.features_to_exclude = get_c2c_feature_lists(args.csv_data_path)
        logger.info(
            f'Inferred {len(options.angle_features)} angle features and '
            f'{len(options.features_to_exclude)} excluded features.'
        )

    # Try to extract wind farm name from path for c2c notebook matching
    path_parts = Path(args.csv_data_path).parts
    c2c_wind_farm = None
    c2c_dataset_id = None
    if args.c2c_example:
        for i, part in enumerate(path_parts):
            if 'wind farm' in part.lower() or 'windfarm' in part.lower():
                c2c_wind_farm = part.split()[-1].upper()  # 'A', 'B', 'C'
                try:
                    c2c_dataset_id = int(Path(args.csv_data_path).stem)
                except ValueError:
                    pass
                break

    print(options)

    # Call the quick_fault_detector function with parsed arguments
    try:
        from .quick_fault_detection import quick_fault_detector
        prediction_results, event_meta_data = quick_fault_detector(
            csv_data_path=args.csv_data_path,
            csv_test_data_path=options.csv_test_data_path,
            train_test_column_name=options.train_test_column_name,
            train_test_mapping=options.train_test_mapping,
            time_column_name=options.time_column_name,
            status_data_column_name=options.status_data_column_name,
            status_mapping=options.status_mapping,
            status_label_confidence_percentage=options.status_label_confidence_percentage,
            features_to_exclude=options.features_to_exclude,
            angle_features=options.angle_features,
            automatic_optimization=options.automatic_optimization,
            enable_debug_plots=options.enable_debug_plots,
            min_anomaly_length=options.min_anomaly_length,
            save_dir=args.results_dir,
            c2c_dataset=True if args.c2c_example else False,
            c2c_wind_farm=c2c_wind_farm,
            c2c_dataset_id=c2c_dataset_id,
        )
        logger.info(f'Fault detection completed. Results are saved in the directory "{args.results_dir}".')
        prediction_results.save(args.results_dir)
        event_meta_data.to_csv(args.results_dir / 'events.csv', index=False)

    except Exception as e:
        logger.error(f'An error occurred: {e}')
        raise


if __name__ == '__main__':
    main()

