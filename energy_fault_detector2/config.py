"""Consolidated config module."""

import os
import logging
from typing import Dict, Optional, List, Any, Callable
import datetime
from abc import ABC
from pathlib import Path

import yaml
from cerberus import Validator

logger = logging.getLogger('energy_fault_detector')

SCHEMA = {'allow_unknown': True}


class InvalidConfigFile(Exception):
    """Raise when config file is not valid"""


class BaseConfig(ABC):
    """Base configuration class.
    either config_filename or config_dict must be provided.
    """

    def __init__(self, config_filename: str = None, config_dict: Dict[str, Any] = None):

        self.configuration_file: str = config_filename
        self.config_dict: Optional[Dict] = config_dict

        # config schema - define in the subclasses
        self._schema: Dict = None
        self._extra_validation_checks = None
        # call self.read_config()

    def __getitem__(self, item) -> Any:
        return self.config_dict[item]

    def __contains__(self, item):
        return item in self.config_dict.keys()

    def __repr__(self):
        return self.config_dict.__repr__()

    def read_config(self, part: str = None) -> None:
        """Read and validate the configuration."""

        if self.configuration_file is not None:
            with open(self.configuration_file, 'r', encoding='utf-8') as f:
                self.config_dict = yaml.safe_load(f)

        if self.config_dict is None:
            raise InvalidConfigFile('The configuration file is empty!')

        # backwards compatibility
        if part is not None:
            if part in self.config_dict:
                self.config_dict = self.config_dict[part]

        if self._schema is None:
            raise ValueError('The `_schema` attribute is missing...')

        self._validate_config(self.config_dict, schema=self._schema, extra_checks=self._extra_validation_checks)

    def update_config(self, new_config_dict: Dict[str, Any]) -> None:
        """Update the configuration. Sets the configuration_file path to None.

        Args:
            new_config_dict: dictionary with the new configuration.
        """

        new_config = self.config_dict.copy()
        new_config.update(new_config_dict)
        self._validate_config(new_config, self._schema, extra_checks=self._extra_validation_checks)
        self.configuration_file = None

    def write_config(self, file_name: Optional[str] = None, overwrite: bool = False) -> None:
        """Write the configuration to a yaml file"""

        if file_name is None and self.configuration_file is None:
            raise ValueError('No file name given and no known configuration file to overwrite.')

        file_name = file_name if file_name is not None else self.configuration_file
        if os.path.exists(file_name) and not overwrite:
            raise FileExistsError(f'File {file_name} already exists and overwrite is set to False.')

        sampler_params = self.config_dict.get('train', {}).get('autoencoder', {}).get('time_series_sampler', {})
        ts_freq = sampler_params.get('ts_freq')
        if ts_freq is not None:
            self.config_dict['train']['autoencoder']['time_series_sampler']['ts_freq'] = repr(ts_freq)

        # remove sampler from autoencoder params dictionary
        ts_sampler = self.config_dict.get('train', {}).get('autoencoder', {}).get('params', {}).get('ts_sampler')
        if ts_sampler is not None:
            self.config_dict['train']['autoencoder']['params'].pop('ts_sampler')

        with open(file_name, 'w', encoding='utf-8') as f:
            yaml.safe_dump(self.config_dict, f)

    @staticmethod
    def _parse_dates(dates: List, dt_format: str = '%Y-%m-%d') -> List:
        """Parse given string dates"""

        parsed = []
        for date in dates:
            if isinstance(date, str):
                date = datetime.datetime.strptime(date, dt_format).date()
            elif isinstance(date, datetime.date):
                pass
            else:
                raise ValueError('Given date %s of type %s cannot be parsed' % date, type(date))
            parsed.append(date)

        return parsed

    def _validate_config(self, config_dict: Dict[str, Any], schema: Dict[str, str],
                         extra_checks: List[Callable[[Dict], None]] = None) -> None:
        """Check whether the provided configuraton has all expected keys.
        If the given file is a valid configuration, the config_dict attribute is set.

        Args:
            config_dict: dictionary containing the configuration
            schema: Cerberus schema to validate against
            extra_checks: list of extra validation checks to run. Should be functions that take the configuration
               dictionary as input and return the (updated) config_dict or raise InvalidConfigFile
        """

        validator = Validator(allow_unknown=True)  # allow_unknown for backwards compat
        if not validator.validate(config_dict, schema):
            raise InvalidConfigFile(f'Configuration is not valid: {validator.errors}')

        for key in list(config_dict.keys()):
            if key not in schema:
                logger.info('Key `%s` is an unknown field and will be ignored.', key)
                config_dict.pop(key)

        if config_dict == {}:
            raise InvalidConfigFile(f'The configuration file is empty for {self.__class__.__name__}.')

        config_dict = validator.normalized(config_dict)

        if extra_checks is not None:
            for extra_check in extra_checks:
                config_dict = extra_check(config_dict)

        self.config_dict = config_dict


# Consider pydantic or data classes instead of cerberus
TRAIN_SCHEMA = {
    'anomaly_score': {
        'type': 'dict',
        'required': True,
        'schema': {
            'name': {'type': 'string', 'required': True},
            'params': {'type': 'dict', 'required': False},
        }
    },
    'autoencoder': {
        'type': 'dict',
        'required': True,
        'schema': {
            'name': {'type': 'string', 'required': True},
            'params': {'type': ['dict', 'list'], 'required': True},
            'verbose': {'type': 'integer', 'required': False},
            'time_series_sampler': {
                'type': 'dict',
               'required': False,
                'allow_unknown': True,
            },
        }
    },
    'data_preprocessor': {
        'type': 'dict',
        'required': True,
        'allow_unknown': False,
        'nullable': True,  # if not specfied, create default pipeline
        'schema': {
            'params': {'type': 'dict', 'required': False, 'nullable': True,},
            'steps': {
                'type': 'list',
                'required': False,
                'nullable': True,
                'schema': {
                    'type': 'dict',
                    'allow_unknown': True
                }
            },
        }
    },
    'threshold_selector': {
        'type': 'dict',
        'required': True,
        'schema': {
            'name': {'type': 'string', 'required': True},
            'fit_on_val': {'type': 'boolean', 'required': False, 'default': False},
            'params': {'type': 'dict', 'required': False},
        }
    },
    'data_clipping': {
        'type': 'dict',
        'required': False,  # no data clipping if not specified
        'schema': {
            'lower_percentile': {'type': 'float', 'required': False},
            'upper_percentile': {'type': 'float', 'required': False},
        }
    },
    'data_splitter': {
        'type': 'dict',
        'required': False,  # defaults if not specified
        'schema': {
            'type': {'type': 'string', 'required': False, 'default': 'BlockDataSplitter',
                     'allowed': ['DataSplitter', 'BlockDataSplitter', 'blocks', 'sklearn', 'train_test_split']},
            'train_block_size': {'type': 'integer', 'required': False, 'dependencies': {'type': ['DataSplitter', 'BlockDataSplitter', 'blocks']}},
            'val_block_size': {'type': 'integer', 'required': False, 'dependencies': {'type': ['DataSplitter', 'BlockDataSplitter', 'blocks']}},
            'validation_split': {'type': 'float', 'required': False, 'dependencies': {'type': ['sklearn', 'train_test_split']}},
            'shuffle': {'type': 'boolean', 'required': False, 'dependencies': {'type': ['sklearn', 'train_test_split']}},
        }
    },
}

ROOT_CAUSE_ANALYSIS_SCHEMA = {
    'alpha': {'type': 'float', 'required': False},
    'init_x_bias': {'type': 'string', 'required': False},
    'num_iter': {'type': 'integer', 'required': False},
    'epsilon': {'type': 'float', 'required': False},
    'verbose': {'type': 'boolean', 'required': False},
}

PREDICT_SCHEMA = {
    'criticality': {'type': 'dict', 'required': False, 'schema': {
        'max_criticality': {'type': 'integer', 'required': False}
    }}
}

CONFIG_SCHEMA = {
    'train': {'type': 'dict', 'schema': TRAIN_SCHEMA, 'required': False, 'allow_unknown': True},
    'predict': {'type': 'dict', 'schema': PREDICT_SCHEMA, 'required': False},
    'root_cause_analysis': {'type': 'dict', 'schema': ROOT_CAUSE_ANALYSIS_SCHEMA, 'required': False},
    'dtype': {'type': 'string', 'required': False, 'allowed': ['float32', 'float64']},
    'seed': {'type': 'integer', 'required': False, 'nullable': True},
}


def _validate_early_stopping(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether early_stopping settings are ok."""

    train_config = config_dict.get('train', {})
    early_stopping = train_config.get('autoencoder', {}).get('params', {}).get('early_stopping', False)

    data_splitter = train_config.get('data_splitter', {})
    validation_split = data_splitter.get('validation_split', 0.0)
    val_block_size = data_splitter.get('val_block_size', 0)

    if not isinstance(validation_split, float):
        validation_split = 0.0

    validation = 0 < validation_split < 1 or val_block_size > 0

    if early_stopping and not validation:
        msg = f'Configuration is not valid: If early_stopping is enabled either validation_split or ' \
              f'val_block_size must be given. If validation_split is used, it must be a float >0 and <1.'
        raise InvalidConfigFile(msg)

    return config_dict


def _parse_timedelta(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Parse timedelta string representation to numpy timedelta."""

    ts_freq = config_dict.get('train', {}).get('autoencoder', {}).get('time_series_sampler', {}).get('ts_freq')
    if ts_freq is not None:
        if isinstance(ts_freq, str):
            if (ts_freq.startswith('np.timedelta64(')
                    or ts_freq.startswith('numpy.timedelta64(')) and ts_freq.endswith(')'):
                import numpy  # needed for eval(ts_freq) in case ts_freq.startswith('numpy.timedelta64('))
                import numpy as np  # needed for eval(ts_freq) in case ts_freq.startswith('np.timedelta64(')
                config_dict['train']['autoencoder']['time_series_sampler']['ts_freq'] = eval(ts_freq)
            else:
                raise ValueError('Unexpected value for `ts_freq` (time_series_sampler params)')
    return config_dict


class Config(BaseConfig):
    """Configuration class. Either config_filename or config_dict must be provided.
    Reads a yaml files with the anomaly detection configuration and sets corresponding settings.
    """

    def __init__(self, config_filename: str = None, config_dict: Dict[str, Any] = None):

        # backwards compatibility
        if config_filename is None:
            if 'data' in config_dict:
                config_dict.pop('data')

        super().__init__(config_filename=config_filename, config_dict=config_dict)
        self._schema = CONFIG_SCHEMA
        self._extra_validation_checks: List[Callable[[Dict], Dict]] = [_parse_timedelta,
                                                                       _validate_early_stopping]
        self.read_config()

    def __getitem__(self, item) -> Any:
        return self.config_dict[item]

    def __contains__(self, item):
        return item in self.config_dict.keys() or item == 'models'

    @property
    def root_cause_analysis(self) -> bool:
        """Whether to run ARCANA."""
        return 'root_cause_analysis' in self.config_dict

    @property
    def arcana_params(self) -> Dict[str, Any]:
        """Get the ARCANA parameters."""
        return self.config_dict.get('root_cause_analysis', {})

    @property
    def data_split_params(self) -> Dict[str, Any]:
        """DataSplitter or train_test_split parameters."""
        return self.config_dict.get('train', {}).get('data_splitter', {})

    @property
    def data_clipping(self) -> bool:
        """Whether to clip training data."""
        return 'data_clipping' in self.config_dict.get('train', {})

    @property
    def data_clipping_params(self) -> Dict[str, Any]:
        """Data clipping parameters."""
        return self.config_dict.get('train', {}).get('data_clipping', {})

    @property
    def max_criticality(self) -> Optional[int]:
        """Max criticality value."""
        return self.config_dict.get('predict', {}).get('criticality', {}).get('max_criticality', 144)

    @property
    def fit_threshold_on_val(self) -> bool:
        """Whether to fit threshold on validation data only."""
        return self.config_dict.get('train', {}).get('threshold_selector', {}).get('fit_on_val', False)

    @property
    def verbose(self) -> int:
        """Verbosity Level of the Autoencoder."""
        return self.config_dict.get('train', {}).get('autoencoder', {}).get('verbose', 1)

    @property
    def dtype(self):
        """Data type, float32 by default."""
        return self.config_dict.get('dtype', 'float32')

    @property
    def seed(self) -> Optional[int]:
        """Random seed for reproducibility. None means no seed is set."""
        return self.config_dict.get('seed', None)


def _build_preprocessor_steps(
    *,
    max_nan_frac: float,
    min_unique_value_count: int,
    max_col_zero_frac: float,
    angle_columns: Optional[List[str]],
    counter_columns: Optional[List[str]],
    imputer_strategy: str,
    scaler: str,
) -> List[Dict[str, Any]]:
    """
    Build the steps specification for the DataPreprocessor pipeline.

    This helper focuses solely on the steps list for the preprocessing pipeline
    and keeps the public function small, readable, and testable.

    Args:
        max_nan_frac (float): Maximum fraction of missing values allowed per column.
        min_unique_value_count (int): Minimal number of unique values required for a column to remain.
        max_col_zero_frac (float): Maximum allowed fraction of zeros in a column (used in the unique-value filter).
        angle_columns (Optional[List[str]]): Optional list of column names to be angle-transformed.
        counter_columns (Optional[List[str]]): Optional list of counter columns to be transformed to differences.
        imputer_strategy (str): SimpleImputer strategy, e.g., "mean", "median", "most_frequent", or "constant".
        scaler (str): Scaler type; supports "standard" (and aliases) or "minmax" (and aliases).

    Returns:
        List[Dict[str, Any]]: A steps list suitable for DataPreprocessor(steps=[...]).

    Notes:

        - The order is kept minimal here; DataPreprocessor enforces proper ordering internally.

    """
    steps: List[Dict[str, Any]] = []

    # Optional counter-diff transformation (DataPreprocessor will place it early).
    if counter_columns:
        steps.append(
            {
                "name": "counter_diff_transformer",
                "params": {
                    "counters": counter_columns,
                    "compute_rate": False,
                    "fill_first": "nan",
                },
            }
        )

    # Column selection: drop columns with too many NaNs.
    steps.append(
        {
            "name": "column_selector",
            "params": {"max_nan_frac_per_col": max_nan_frac},
        }
    )

    # Filter for columns with very few unique values or many zeros.
    steps.append(
        {
            "name": "low_unique_value_filter",
            "params": {
                "min_unique_value_count": min_unique_value_count,
                "max_col_zero_frac": max_col_zero_frac,
            },
        }
    )

    # Optional angle transformer (e.g., degrees => sin/cos).
    if angle_columns:
        steps.append(
            {
                "name": "angle_transformer",
                "params": {"angles": angle_columns},
            }
        )

    # Explicit imputer; adding it avoids relying on DataPreprocessor defaults.
    steps.append(
        {
            "name": "simple_imputer",
            "params": {"strategy": imputer_strategy},
        }
    )

    # Final scaler with aliases supported for convenience.
    scaler_key = scaler.lower()
    if scaler_key in ("standard", "standardize", "standard_scaler"):
        steps.append({"name": "standard_scaler"})
    elif scaler_key in ("minmax", "minmax_scaler", "normalize"):
        steps.append({"name": "minmax_scaler"})
    else:
        raise ValueError(
            f"Unknown scaler '{scaler}'. Use 'standard' (aka 'standardize') or 'minmax'."
        )

    return steps


def generate_quickstart_config(
    output_path: Optional[Path] = "base_config.yaml",
    *,
    # Preprocessor configuration
    max_nan_frac: float = 0.05,
    min_unique_value_count: int = 2,
    max_col_zero_frac: float = 1.0,
    angle_columns: Optional[List[str]] = None,
    counter_columns: Optional[List[str]] = None,
    imputer_strategy: str = "mean",
    scaler: str = "standard",
    # Early stopping
    early_stopping: bool = False,
    validation_split: float = 0.2,
    # Thresholding
    threshold_quantile: float = 0.99,
    # Autoencoder defaults
    batch_size: int = 128,
    code_size: int = 20,
    epochs: int = 10,
    layers: Optional[List[int]] = None,
    learning_rate: float = 1e-3,
) -> Config:
    """
    Generate a minimal, valid configuration for EnergyFaultDetector.

    This function returns a configuration dictionary that uses the steps-based
    DataPreprocessor and sensible defaults for training. It can also write the
    configuration to YAML if an output path is supplied.

    Example:
        from energy_fault_detector import FaultDetector, Config
        cfg = generate_quickstart_config(output_path=None)
        fault_detector = FaultDetector(config=Config(config_dict=cfg))

    Args:
        output_path (Optional[Path]): YAML output path; set None to return only the dict.
        max_nan_frac (float): Max fraction of missing values per column for selection. Default: 0.05
        min_unique_value_count (int): Minimal unique values required to keep a column. Default: 2
        max_col_zero_frac (float): Max fraction of zeros allowed in a column. Default: 1.0
        angle_columns (Optional[List[str]]): Optional columns to transform as angles (sin/cos). Default: None
        counter_columns (Optional[List[str]]): Optional counter columns to convert to differences. Default: None
        imputer_strategy (str): Strategy for SimpleImputer ("mean", "median", etc.). Default: mean
        scaler (str): Scaler selection ("standard" or "minmax"; common aliases allowed). Default: standard
        early_stopping (bool): Enable early stopping in the autoencoder training. Default: False
        validation_split (float): Fraction for validation in sklearn splitter (0 < val < 1).
        threshold_quantile (float): Quantile for the "quantile" threshold selector. Default: 0.99
        batch_size (int): Autoencoder batch size. Default: 128
        code_size (int): Bottleneck code size. Default: 20
        epochs (int): Number of training epochs. Default: 10
        layers (Optional[List[int]]): Autoencoder layer sizes; defaults to [200, 100, 50] if None.
        learning_rate (float): Optimizer learning rate.

    Returns:
        Config: Configuration ready to use: FaultDetector(config).

    Raises:
        ValueError: If early_stopping is True but validation_split is not in (0, 1).
    """
    if not (0 < validation_split < 1.0):
        raise ValueError("validation_split must be in (0, 1).")

    # Fallback layers if none provided by user
    if layers is None:
        layers = [200, 100, 50]

    # Build the preprocessor steps list
    steps = _build_preprocessor_steps(
        max_nan_frac=max_nan_frac,
        min_unique_value_count=min_unique_value_count,
        max_col_zero_frac=max_col_zero_frac,
        angle_columns=angle_columns,
        counter_columns=counter_columns,
        imputer_strategy=imputer_strategy,
        scaler=scaler,
    )

    # Assemble training configuration
    train_config: Dict[str, Any] = {
        "data_preprocessor": {"steps": steps},
        "data_splitter": {
            "type": "sklearn",
            "validation_split": validation_split,
            "shuffle": True,
        },
        "autoencoder": {
            "name": "default",
            "params": {
                "batch_size": batch_size,
                "code_size": code_size,
                "early_stopping": early_stopping,
                "epochs": epochs,
                "layers": layers,
                "learning_rate": learning_rate,
            },
            "verbose": 1,
        },
        "anomaly_score": {"name": "rmse"},
        "threshold_selector": {
            "fit_on_val": False,
            "name": "quantile",
            "params": {"quantile": threshold_quantile},
        },
        # Optional clipping (disabled by default; uncomment to enable):
        # "data_clipping": {"lower_percentile": 0.001, "upper_percentile": 0.999},
    }

    config = Config(config_dict={"train": train_config})

    # Optionally write YAML
    if output_path:
        config.write_config(output_path)

    return config
