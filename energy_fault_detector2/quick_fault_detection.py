"""Quick fault detection module - consolidated from multiple source files.

This module contains functionality for quick fault detection, including:
- Configuration selection and optimization
- Data loading from CSV files
- Hyperparameter optimization using Optuna
- Output generation and visualization
- Main quick fault detector interface
"""

import os
import pathlib
import logging
from pathlib import Path
from typing import Union, List, Optional, Tuple, Any
import chardet
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
import optuna as op
from sklearn.decomposition import PCA

from energy_fault_detector2.fault_detector import FaultDetector
from energy_fault_detector2.config import Config
from energy_fault_detector2.core._logs import setup_logging
from energy_fault_detector2.utils import create_events
from energy_fault_detector2.root_cause_analysis import calculate_mean_arcana_importances
from energy_fault_detector2.core.fault_detection_result import FaultDetectionResult
import energy_fault_detector2.utils as viz

pd.set_option('future.no_silent_downcasting', True)

logger = logging.getLogger('energy_fault_detector')
here = pathlib.Path(__file__).parent.resolve()

output_info = """The QuickFaultDetector's output may include features that were transformed during the 
anomaly-detection process. To avoid false anomalies, any given angle features are first converted into continuous 
representations via sine and cosine transformations. These transformed features can appear as 'feature_sine' and 
'feature_cosine' in the RCA importance plots."""


# ==================== Configuration Functions ====================

def select_config(train_data: pd.DataFrame, normal_index: Union[pd.Series, None],
                  status_label_confidence_percentage: float, features_to_exclude: Union[List[str], None],
                  angles: Union[List[str], None], automatic_optimization: bool) -> Config:
    """ Selects a suitable config for the given data. The config is determined based on the data dimension and a
    PCA. If automatic optimization is True an optuna hyperparameter optimization is done for the autoencoder.

    Args:
        train_data (pd.DataFrame): Dataframe containing numerical values
        normal_index (Union[pd.Series, None]): Contains boolean information about which rows of train_data are normal
            and which contain anomalous behavior.
        status_label_confidence_percentage (Optional float): Determines the quantile for quantile threshold method.
        features_to_exclude (Union[List[str], None]): List of column names of train_data which should be ignored.
        angles (Union[List[str], None]): List of column names of angle features in train_data which need
            specialized preprocessing.
        automatic_optimization (bool): If True an optuna hyperparameter optimization is done for the autoencoder.

    Returns:
        Config: (optimized) config object for the AnomalyDetector.
    """
    config_path = here / 'base_config.yaml'
    config = Config(config_filename=str(config_path))
    config = update_preprocessor_config(config=config, features_to_exclude=features_to_exclude, angles=angles)
    config = update_threshold_config(config=config, quantile=status_label_confidence_percentage)
    # PCA needs NaN-free data. Apply the same minimal cleaning as the preprocessor:
    #   1. Use normal rows only (mirrors x_normal = x[y] in preprocess_train_data)
    #   2. Drop columns with >20% NaN  (mirrors column_selector max_nan_frac_per_col=0.2)
    #   3. Fill remaining NaN with column mean (mirrors simple_imputer strategy='mean')
    pca_data = train_data[normal_index] if normal_index is not None else train_data
    pca_data = pca_data.dropna(axis=1, thresh=int(len(pca_data) * 0.8))
    pca_data = pca_data.fillna(pca_data.mean())
    pca_code_size = int(PCA(n_components=0.99).fit(pca_data.values).n_components_)
    if automatic_optimization:
        logger.info('Optimizing Hyperparameters... (this can take some time)')
        autoencoder_params = automatic_hyper_opt(config=config, train_data=train_data,
                                                 normal_index=normal_index, pca_code_size=pca_code_size,
                                                 num_trials=10)
    else:
        # Rework if there are implemented autoencoder models which do not have the parameter 'code_size'.
        prepped_train_data, _, _ = FaultDetector(config).preprocess_train_data(sensor_data=train_data,
                                                                               normal_index=normal_index)
        autoencoder_params = {'code_size': pca_code_size, 'layers': [max(prepped_train_data.shape[1], 20),
                                                                     max(int(prepped_train_data.shape[1] / 2), 10),
                                                                     max(int(prepped_train_data.shape[1] / 4), 5),
                                                                     ]}
    config = update_autoencoder_config(config=config, autoencoder_params=autoencoder_params)
    return config


def update_preprocessor_config(config: Config, features_to_exclude: Union[List[str], None],
                               angles: Union[List[str], None]) -> Config:
    """ Updates data preprocessor parameters in the config with user given metadata for features.

    Args:
        config (Config): Config object for an AnomalyDetector.
        features_to_exclude (Union[List[str], None]): List of column names which should be ignored.
        angles (Union[List[str], None]): List of column names of angle features which need
            specialized preprocessing.

    Returns:
        Config: Updated config object.
    """

    if features_to_exclude is not None:
        if config['train']['data_preprocessor'].get('params'):
            # old data preprocessing configuration style
            config['train']['data_preprocessor']['params']['features_to_exclude'] = features_to_exclude
        else:
            # new configuration style
            steps = config['train']['data_preprocessor'].setdefault('steps', [])
            column_selector_found = False
            for step in steps:
                if step['name'] == 'column_selector':
                    step['params']['features_to_exclude'] = features_to_exclude
                    column_selector_found = True
                    break
            if not column_selector_found:
                steps.append({'name': 'column_selector', 'params': {'features_to_exclude': features_to_exclude}})
    if angles is not None:
        if config['train']['data_preprocessor'].get('params'):
            # old data preprocessing configuration style
            config['train']['data_preprocessor']['params']['angles'] = angles
        else:
            # new configuration style
            steps = config['train']['data_preprocessor'].setdefault('steps', [])
            angle_transformer_found = False
            for step in steps:
                if step['name'] == 'angle_transformer':
                    step['params']['angles'] = angles
                    angle_transformer_found = True
                    break
            if not angle_transformer_found:
                steps.append({'name': 'angle_transformer', 'params': {'angles': angles}})
    return config


def update_autoencoder_config(config: Config, autoencoder_params: dict) -> Config:
    """ Updates autoencoder parameters in the config with the new (optimized) parameters.

    Args:
        config (Config): Config object for an AnomalyDetector.
        autoencoder_params (dict): Dictionary defining new parameter values for the autoencoder

    Returns:
        Config: Updated config object.
    """
    config['train']['autoencoder']['params'].update(autoencoder_params)
    return config


def update_threshold_config(config: Config, quantile: float) -> Config:
    """ Updates threshold parameters in the config.

    Args:
        config (Config): Config object for an AnomalyDetector.
        quantile: Quantile for the quantile threshold method (must be a float between 0 and 1)

    Returns:
        Config: Updated config object.
    """
    if quantile > 1:
        logger.warning(f'Quantile for reconstruction error threshold was specified as {quantile} which larger than 1.'
                       f'To avoid an exception quantile will be set to the default value 0.95')
        quantile = 0.95
    if quantile < 0:
        logger.warning(f'Quantile for reconstruction error threshold was specified as {quantile} which smaller than 0.'
                       f'To avoid an exception quantile will be set to the default value 0.95')
        quantile = 0.95
    config['train']['threshold_selector']['params']['quantile'] = quantile
    return config


# ==================== Data Loading Functions ====================

def detect_encoding(file_path: str) -> str:
    """ Uses chardet to detect the encoding of the file """
    file_size = os.path.getsize(file_path)
    bytes_to_read = min(file_size, 10000)
    with open(file_path, 'rb') as f:
        raw_data = f.read(bytes_to_read)  # Read first 10,000 bytes
        result = chardet.detect(raw_data)
        return result['encoding']


def detect_separator(file_path: str, encoding: str) -> str:
    """ Estimates the seperator based on the number of occurrences. """
    with open(file_path, 'r', encoding=encoding) as f:
        first_line = f.readline()
        possible_separators = [',', ';', '\t', '|']
        separator_count = {sep: first_line.count(sep) for sep in possible_separators}
        return max(separator_count, key=separator_count.get)


def read_csv_file(csv_data_path: str, time_column_name: Union[str, None]) -> pd.DataFrame:
    """ Checks if the csv file exists and extracts a dataframe after determining the file encoding and the seperator.
    if time_column_name is not None this column is set as index. If csv_data_path does not point to a file an
    exception is raised.

    Args:
        csv_data_path (str): Path to a csv-file containing data.
        time_column_name (Union[str, None]): Name of the time stamp column in the data.

    Returns:
        pd.DataFrame: Contents of csv_data_path
    """
    if os.path.isfile(csv_data_path):
        encoding = detect_encoding(file_path=csv_data_path)
        sep = detect_separator(file_path=csv_data_path, encoding=encoding)
        df = pd.read_csv(csv_data_path, sep=sep, encoding=encoding)
        # Cast column names to string
        df.columns = df.columns.astype(str)
        if time_column_name is not None:
            try:
                df[time_column_name] = pd.to_datetime(df[time_column_name])
            except ValueError:
                df[time_column_name] = pd.to_datetime(df[time_column_name], dayfirst=True)
            df = df.set_index(time_column_name)
        return df
    else:
        raise ValueError(f'The specified data path {csv_data_path} is not valid.')


def get_sensor_data(df: pd.DataFrame) -> pd.DataFrame:
    """ Selects all features from df which are either numeric features or features which can be casted to numeric
    datatypes """
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    other_cols = df.select_dtypes(exclude=['number']).columns.tolist()
    castable_cols = []
    for column in other_cols:
        try:
            # errors='coerce' and checking for NaNs could also be used under the condition that there are no NaNs
            # in the data
            df[column] = pd.to_numeric(df[column])
            castable_cols.append(column)
        except ValueError:
            pass
    return df[numeric_cols + castable_cols]


def get_boolean_feature(df: pd.DataFrame, bool_data_column_name: Optional[str] = None,
                        boolean_mapping: Optional[dict] = None) -> Optional[pd.Series]:
    """ Extracts a boolean feature from the dataframe df. If the specified column does not contain boolean values and
    boolean mapping is provided, casting of the column is attempted. If the casting fails None is returned.

    Args:
        df (pd.DataFrame): DataFrame containing data.
        bool_data_column_name (Optional[str]): Name of the column where the boolean feature is located. Default is None.
        boolean_mapping (Optional[dict]): Dictionary defining a mapping of non-boolean values in bool_data_column to
            booleans

    Returns:
        Pandas Series containing booleans or None if casting steps fail or if the column does not exist.
    """
    if bool_data_column_name is not None:
        if bool_data_column_name in df.columns:
            feature = apply_boolean_mapping(data=df[bool_data_column_name], mapping=boolean_mapping)
            try:
                boolean_feature = feature.astype(bool)
            except ValueError:
                logger.warning(f'Boolean feature {bool_data_column_name} could not be evaluated, since data can not be '
                               f'cast to boolean.')
                boolean_feature = None
        else:
            logger.warning(f'{bool_data_column_name} is not a feature of the provided dataset.')
            boolean_feature = None
    else:
        boolean_feature = None
    return boolean_feature


def apply_boolean_mapping(data: pd.Series, mapping: Optional[dict]) -> pd.Series:
    """ Applies the provided boolean mapping to the data if the mapping is valid. """
    if mapping is None:
        return data
    else:
        is_valid = validate_mapping(mapping=mapping, data_type=data.dtype)
        if is_valid:
            return data.replace(mapping)
        else:
            raise ValueError('Invalid Mapping for boolean data was provided.')


def validate_mapping(mapping: dict, data_type: Any) -> bool:
    """ Validates the data types of keys and values in the mapping dictionary. """
    for key, value in mapping.items():
        try:
            # test if casting the key to data_type is possible
            pd.Series([key], dtype=data_type)
        except ValueError:
            return False
        if not isinstance(value, bool):
            try:
                # test if casting the value to bool is possible and replace the value with a bool
                new_value = bool(value)
                mapping[key] = new_value
            except ValueError:
                return False
    return True


def load_data(csv_data_path: str, train_test_column_name: Optional[str] = None,
              train_test_mapping: Optional[dict] = None, time_column_name: Optional[str] = None,
              status_data_column_name: Optional[str] = None, status_mapping: Optional[dict] = None
              ) -> Tuple[pd.DataFrame, pd.Series, Optional[pd.DataFrame]]:
    """ Load data from csv_data_path and split it into numerical data and normal_index. Optionally performs a train test
    split is performed if train_test_column_name is not None.

    Args:
        csv_data_path (str): Path to a csv-file containing tabular data which must contain training data for the
            autoencoder. This data can also contain test data for evaluation, but in this case train_test_column and
            optionally train_test_mapping must be provided.
        train_test_column_name (Optional str): Name of the column which specifies which part of the data in
            csv_data_path is training data and which is test data. If this column does not contain boolean values or
            values which can be cast into boolean values, then train_test_mapping must be provided. Default is None.
        train_test_mapping (Optional dict): Dictionary which defines a mapping of all non-boolean values in the
            train_test_column to booleans. Keys of the dictionary must be values from train_test_column, and they must
            have a datatype which can be cast to the datatype of train_test_column. Values of this dictionary must be
            booleans or at least castable to booleans. Default is None.
        time_column_name (Optional str): Name of the column containing time stamp information.
        status_data_column_name (Optional str): Name of the column which specifies the status of each row in
            csv_data_path. The status is used to define which rows represent normal behavior (i.e. which rows can be
            used for the autoencoder training) and which rows contain anomalous behavior. If this column does not
            contain boolean values, status_mapping must be provided. If status_data_column_name is not provided, all
            rows in csv_data_path are assumed to be normal and a warning will be logged. Default is None.
        status_mapping: Dictionary which defines a mapping of all non-boolean values in the
            status_data_column to booleans. Keys of the dictionary must be values from status_data_column, and they must
            have a datatype which can be cast to the datatype of train_test_column. Values of this dictionary must be
            booleans or at least castable to booleans. Default is None.

    Returns: tuple
        train_data: numerical data of the training section of the data.
        normal_index: boolean series specifying which samples of the training data are normal.
        test_data (Union[pd.DataFrame, None]): numerical data of the test section of the data. Is only not None if
        train_test_column_name is given.
    """
    df = read_csv_file(csv_data_path=csv_data_path, time_column_name=time_column_name)
    # train test data split assumes that True stands for training data and False for prediction data
    train_test_split = get_boolean_feature(df=df, bool_data_column_name=train_test_column_name,
                                           boolean_mapping=train_test_mapping)
    sensor_data = get_sensor_data(df=df)
    normal_index = get_boolean_feature(df=df, bool_data_column_name=status_data_column_name,
                                       boolean_mapping=status_mapping)
    if normal_index is None:
        logger.warning('No status information was provided for the training data. The normal behavior model will be '
                       'trained on the entire provided training data which may lead to distorted normal behavior '
                       'models if the training data does not contain exclusively normal behavior.')
    if train_test_split is not None:
        train_data = sensor_data[train_test_split]
        if normal_index is not None:
            normal_index = normal_index[train_test_split]
        test_data = sensor_data[~train_test_split]
    else:
        train_data = sensor_data
        test_data = None
    return train_data, normal_index, test_data


def load_train_test_data(csv_data_path: str, csv_test_data_path: Optional[str] = None,
                         train_test_column_name: Optional[str] = None, train_test_mapping: Optional[dict] = None,
                         time_column_name: Optional[str] = None, status_data_column_name: Optional[str] = None,
                         status_mapping: Optional[dict] = None
                         ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """ This function extracts numerical training and test data from csv-files and provides a normal index for the
    training data. If multiple sources of test data are given, both sources will be fused into one test data set.
    If no test data is provided an exception is raised.

    Args:
        csv_data_path (str): Path to a csv-file containing tabular data which must contain training data for the
            autoencoder. This data can also contain test data for evaluation, but in this case train_test_column and
            optionally train_test_mapping must be provided.
        csv_test_data_path (Optional str): Path to a csv file containing test data for evaluation. If test data is
            provided in both ways (i.e. via csv_test_data_path and in csv_data_path + train_test_column) then both test
            data sets will be fused into one. Default is None.
        train_test_column_name (Optional str): Name of the column which specifies which part of the data in
            csv_data_path is training data and which is test data. If this column does not contain boolean values or
            values which can be cast into boolean values, then train_test_mapping must be provided. Default is None.
        train_test_mapping (Optional dict): Dictionary which defines a mapping of all non-boolean values in the
            train_test_column to booleans. Keys of the dictionary must be values from train_test_column, and they must
            have a datatype which can be cast to the datatype of train_test_column. Values of this dictionary must be
            booleans or at least castable to booleans. Default is None.
        time_column_name (Optional str): Name of the column containing time stamp information.
        status_data_column_name (Optional str): Name of the column which specifies the status of each row in
            csv_data_path. The status is used to define which rows represent normal behavior (i.e. which rows can be
            used for the autoencoder training) and which rows contain anomalous behavior. If this column does not
            contain boolean values, status_mapping must be provided. If status_data_column_name is not provided, all
            rows in csv_data_path are assumed to be normal and a warning will be logged. Default is None.
        status_mapping: Dictionary which defines a mapping of all non-boolean values in the
            status_data_column to booleans. Keys of the dictionary must be values from status_data_column, and they must
            have a datatype which can be cast to the datatype of train_test_column. Values of this dictionary must be
            booleans or at least castable to booleans. Default is None.

    Returns: tuple
        train_data (pd.DataFrame): Contains training data for the AnomalyDetector (only numeric values).
        train_normal_index (pd.Series): Contains boolean information about which rows of train_data are normal and which
        contain anomalous behavior.
        test_data (pd.DataFrame): Contains test data for the AnomalyDetector (only numeric values).
    """
    train_data, train_normal_index, test_data = load_data(csv_data_path=csv_data_path,
                                                          time_column_name=time_column_name,
                                                          status_data_column_name=status_data_column_name,
                                                          status_mapping=status_mapping,
                                                          train_test_column_name=train_test_column_name,
                                                          train_test_mapping=train_test_mapping)
    # normal index for prediction data can be ignored
    if csv_test_data_path is not None:
        separated_test_data, _, _ = load_data(csv_data_path=csv_test_data_path, time_column_name=time_column_name,
                                              status_data_column_name=None)
    else:
        separated_test_data = None

    if test_data is None and separated_test_data is None:
        raise ValueError('Neither separate test data nor a train-test-split was provided.')

    if test_data is not None and separated_test_data is not None:
        logger.warning('csv prediction data path and train test column name are both specified. Since there are two'
                       'sources of prediction data, the data will be concatenated into one prediction data set.')
        test_data = pd.concat([test_data, separated_test_data])
    elif separated_test_data is not None:
        test_data = separated_test_data
    return train_data, train_normal_index, test_data


# ==================== Optimization Functions ====================

def automatic_hyper_opt(config: Config, train_data: pd.DataFrame, normal_index: Union[pd.Series, None],
                        pca_code_size: int, num_trials: int) -> dict:
    """ Uses optuna to optimize the autoencoder hyperparameters 'batch_size', 'epochs', 'learning_rate', 'layers', and
    'code_size' with respect to the MSE of the reconstructions on the validation data.

    Args:
        config (Config): Config object
        train_data (pd.DataFrame): DataFrame containing training data
        normal_index (Union[pd.Series, None]): Series containing boolean information about the training data status.
            Can also be omitted.
        pca_code_size (int): recommended code_size based on a 99% variance explaining PCA.
        num_trials (int): number of trials for the hyperparameter optimization

    Returns:
        dict: Dictionary containing parameter names as keys and optimized values as values.
    """
    batch_sizes = [32, 64, 128]
    epochs = [10, 20, 30, 40, 50]
    learning_rate = (1e-5,  # low
                     0.01  # high
                     )
    prepped_train_data, _, _ = FaultDetector(config).preprocess_train_data(sensor_data=train_data,
                                                                           normal_index=normal_index)
    input_dim = prepped_train_data.shape[1]
    # Define layer parameter ranges based on input dimension
    if input_dim <= 10:
        layers_0 = (10,  # low
                    40  # high
                    )
        layers_1 = (10,  # low
                    20  # high
                    )
        layers_2 = (5,  # low
                    10  # high
                    )
        code_size = (max(pca_code_size - 5, 1),  # low
                     pca_code_size  # high
                     )
    elif input_dim <= 20:
        layers_0 = (20,  # low
                    75  # high
                    )
        layers_1 = (25,  # low
                    50  # high
                    )
        layers_2 = (15,  # low
                    25  # high
                    )
        code_size = (max(pca_code_size - 5, 1),  # low
                     pca_code_size  # high
                     )
    else:
        layers_0 = (input_dim - int(input_dim / 5),  # low
                    input_dim + int(input_dim / 5)  # high
                    )
        num_neurons = int(input_dim / 2)
        layers_1 = (num_neurons - int(num_neurons / 5),  # low
                    num_neurons + int(num_neurons / 5)  # high
                    )
        num_neurons = int(input_dim / 4)
        layers_2 = (num_neurons - int(num_neurons / 5),  # low
                    num_neurons + int(num_neurons / 5)  # high
                    )
        code_size = (max(pca_code_size - int(pca_code_size / 5), 1),  # low
                     pca_code_size  # high
                     )

    def reconstruction_mse(trial: op.Trial) -> float:
        """Samples new hyperparameters. fits a new model and returns the reconstruction error (MSE) of the validation
        data.

        Args:
            trial: optuna Trial object

        Returns:
            MSE of the reconstruction on validation data.
        """

        params = config.config_dict['train']['autoencoder']['params']

        # sample new parameters
        params['batch_size'] = int(trial.suggest_categorical(
            name='batch_size', choices=batch_sizes
        ))
        params['learning_rate'] = trial.suggest_float(
            name='learning_rate', low=learning_rate[0], high=learning_rate[1], log=True
        )
        params['epochs'] = int(trial.suggest_categorical(
            name='epochs', choices=epochs
        ))

        # architecture
        params['layers'][0] = trial.suggest_int(
            name='layers_0', low=layers_0[0], high=layers_0[1]
        )
        params['layers'][1] = trial.suggest_int(
            name='layers_1', low=layers_1[0], high=layers_1[1]
        )
        params['layers'][1] = trial.suggest_int(
            name='layers_2', low=layers_2[0], high=layers_2[1]
        )
        params['code_size'] = trial.suggest_int(
            name='code_size', low=code_size[0], high=code_size[1]
        )

        # update the configuration
        config.update_config(config.config_dict)

        # create a new model using our new configuration and train the model
        model = FaultDetector(config)
        # For autoencoder optimization, we do not need to fit a threshold
        training_dict = model.fit(train_data, normal_index=normal_index, fit_autoencoder_only=True,
                      save_models=False)

        # Calculate the MSE of the reconstruction errors of the validation data - this is minimized
        deviations = training_dict.val_recon_error
        score = float(np.mean((np.square(deviations))))

        # help garbage collection
        del model

        return score

    study = op.create_study(sampler=op.samplers.TPESampler(),
                            study_name='autoencoder_optimization',
                            direction='minimize')

    autoencoder_params = config.config_dict['train']['autoencoder']['params']
    study.enqueue_trial(params={
        'batch_size': autoencoder_params['batch_size'],
        'learning_rate': autoencoder_params['learning_rate'],
        'layers_0': input_dim,
        'layers_1': int(input_dim / 2),
        'layers_2': int(input_dim / 4),
        'code_size': pca_code_size,
    })

    study.optimize(reconstruction_mse, n_trials=num_trials)

    best_params = study.best_params
    layers = [best_params.pop('layers_0'), best_params.pop('layers_1'), best_params.pop('layers_2')]
    best_params['layers'] = layers
    return best_params


# ==================== Output Functions ====================

def generate_output_plots(anomaly_detector: FaultDetector, train_data: pd.DataFrame,
                          normal_index: Union[pd.Series, None], test_data: pd.DataFrame, event_meta_data: pd.DataFrame,
                          arcana_mean_importances: List[pd.Series], arcana_losses: List[pd.DataFrame],
                          save_dir: Optional[str] = None) -> None:
    """ Generates output plots based on failure detection results. The default output presented in a subplot with
    2 rows and 2 columns containing:
    1. Prediction anomaly score plot with marked anomaly events + threshold
    2. Training anomaly score plot + threshold
    3. Learning curve plot of the autoencoder
    4. Optionally RCA importances if anomaly events have been detected.
    Optional debug plots are provided if arcana_losses are provided.

    Args:
        anomaly_detector (FaultDetector): Trained AnomalyDetector instance
        train_data (pd.DataFrame): dataframe containing the numerical data used for the AnomalyDetector training.
        normal_index (Union[pd.Series, None]):
        test_data (pd.DataFrame): dataframe containing the data used for evaluation.
        event_meta_data (pd.Dataframe): Potentially empty dataframe containing information about event starts, ends and
            durations if there are anomaly events.
        arcana_mean_importances (List[pd.Series]): If anomalies are present this list contains a pandas series
            for each event which contains the mean Arcana-importance values for every feature in the data.
        arcana_losses (List[pd.DataFrame]): Potentially empty List of dataframe containing recorded ARCANA losses for
            each event if the losses were tracked.
        save_dir (Optional[str]): Directory to save the output plots. If not provided, the plots are not saved.
            Defaults to None.

    """
    fig, axs = plt.subplots(nrows=2, ncols=2)
    fig.set_figheight(15)
    fig.set_figwidth(15)
    axs[0, 0].set_title('Anomaly Score of Prediction Data')
    viz.plot_score_with_threshold(model=anomaly_detector, data=test_data, normal_index=None, ax=axs[0, 0])
    axs[0, 0].set_yscale('log')
    for i in range(len(event_meta_data)):
        axs[0, 0].axvspan(event_meta_data.iloc[i]['start'],
                          event_meta_data.iloc[i]['end'], alpha=0.1, color='red')
    axs[0, 1].set_title('Anomaly Score During Training')
    viz.plot_score_with_threshold(model=anomaly_detector, data=train_data, normal_index=normal_index, ax=axs[0, 1])
    axs[0, 1].set_yscale('log')

    viz.plot_learning_curve(anomaly_detector, ax=axs[1, 0])
    axs[1, 0].set_title('Model Learning curve')
    if len(arcana_mean_importances) > 0:
        longest_event_info = event_meta_data[event_meta_data['duration'] == event_meta_data['duration'].max()]
        longest_event_index = longest_event_info.index[0]
        viz.plot_arcana_mean_importances(importances=arcana_mean_importances[longest_event_index],
                                         top_n_features=min(5, train_data.shape[1]),
                                         ax=axs[1, 1])
        title = f'RCA-Importances {event_meta_data.at[longest_event_index, "start"]} - ' \
                f'{event_meta_data.at[longest_event_index, "end"]}'
        axs[1, 1].set_title(title)

        for i, arcana_mean_importance in enumerate(arcana_mean_importances):
            new_fig, ax = viz.plot_arcana_mean_importances(importances=arcana_mean_importance,
                                                           top_n_features=min(5, train_data.shape[1]))
            title = f'RCA-Importances {event_meta_data.at[i, "start"]} - {event_meta_data.at[i, "end"]}'
            ax.set_title(title)
            filename = (f'./arcana_importances_{i}.png' if save_dir is None
                        else os.path.join(save_dir, f'arcana_importances_{i}.png'))
            new_fig.savefig(filename, format='png')
            plt.close(fig=new_fig)

        if len(arcana_losses) > 0:
            # If Arcana losses are given, do loss plots for debugging
            viz.plot_arcana_losses(losses=arcana_losses[longest_event_index])
    else:
        axs[1, 1].text(0.5, 0.5, "No anomaly events detected.",
                       ha='center', va='center', fontsize=14, bbox=dict(boxstyle='round,pad=0.5',
                                                                        facecolor='white',
                                                                        edgecolor='black',
                                                                        linewidth=1.5)
                       )
    plt.tight_layout()

    if save_dir is not None:
        fig.savefig(os.path.join(save_dir, 'results.png'), dpi=300)

    plt.close(fig)


# ==================== Main Quick Fault Detector ====================

def quick_fault_detector(csv_data_path: str | Path, csv_test_data_path: Optional[str | Path] = None,
                         train_test_column_name: Optional[str] = None, train_test_mapping: Optional[dict] = None,
                         time_column_name: Optional[str] = None, status_data_column_name: Optional[str] = None,
                         status_mapping: Optional[dict] = None,
                         status_label_confidence_percentage: Optional[float] = 0.95,
                         features_to_exclude: Optional[List[str]] = None, angle_features: Optional[List[str]] = None,
                         automatic_optimization: bool = True, enable_debug_plots: bool = False,
                         min_anomaly_length: int = 18, save_dir: Optional[str | Path] = None,
                         model_name: Optional[str] = None, return_details: bool = False,
                         c2c_dataset: bool = False, c2c_wind_farm: Optional[str] = None, c2c_dataset_id: Optional[int] = None
                         ) -> Tuple[FaultDetectionResult, pd.DataFrame] | Tuple[
                             FaultDetectionResult,
                             pd.DataFrame,
                             List[pd.DataFrame],
                             List[pd.Series],
                             dict
                         ]:
    """Analyzes provided data using an autoencoder based approach for identifying anomalies based on a learned normal
    behavior. Anomalies are then aggregated to events and further analyzed.
    Runs the entire fault detection module chain in one function call. Sections of this function call are:
    1. Data Loading and verification
    2. Config selection and optimization
    3. AnomalyDetector training
    4. AnomalyDetector prediction
    5. Event aggregation
    6. ARCANA-Analysis of detected events
    7. Visualization of output

    Args:
        csv_data_path (str): Path to a csv-file containing tabular data which must contain training data for the
            autoencoder. This data can also contain test data for evaluation, but in this case train_test_column and
            optionally train_test_mapping must be provided.
        csv_test_data_path (Optional str): Path to a csv file containing test data for evaluation. If test data is
            provided in both ways (i.e. via csv_test_data_path and in csv_data_path + train_test_column) then both test
            data sets will be fused into one. Default is None.
        train_test_column_name (Optional str): Name of the column which specifies which part of the data in
            csv_data_path is training data and which is test data. If this column does not contain boolean values or
            values which can be cast into boolean values, then train_test_mapping must be provided.
            True values are interpreted as training data. Default is None.
        train_test_mapping (Optional dict): Dictionary which defines a mapping of all non-boolean values in the
            train_test_column to booleans. Keys of the dictionary must be values from train_test_column, and they must
            have a datatype which can be cast to the datatype of train_test_column. Values of this dictionary must be
            booleans or at least castable to booleans. Default is None.
        time_column_name (Optional str): Name of the column containing time stamp information.
        status_data_column_name (Optional str): Name of the column which specifies the status of each row in
            csv_data_path. The status is used to define which rows represent normal behavior (i.e. which rows can be
            used for the autoencoder training) and which rows contain anomalous behavior. If this column does not
            contain boolean values, status_mapping must be provided. If status_data_column_name is not provided, all
            rows in csv_data_path are assumed to be normal and a warning will be logged. Default is None.
        status_mapping (Optional dict): Dictionary which defines a mapping of all non-boolean values in the
            status_data_column to booleans. Keys of the dictionary must be values from status_data_column, and they must
            have a datatype which can be cast to the datatype of train_test_column. Values of this dictionary must be
            booleans or at least castable to booleans. True values are interpreted as normal status. Default is None.
        status_label_confidence_percentage (Optional float): Specifies how sure the user is that the provided status 
            labels and derived normal_indexes are correct. This determines the quantile for quantile threshold method.
            Default is 0.95.
        features_to_exclude (Optional[List[str]]): List of column names which are present in the csv-files but which
            should be ignored for this failure detection run. Default is None.
        angle_features (Optional[List[str]]): List of column names which represent angle-features. This enables a
            specialized preprocessing of angle features, which might otherwise hinder the failure detection process.
            Default is None.
        automatic_optimization (bool): If True, an automatic hyperparameter optimization is done based on the dimension
            of the provided dataset. Default is True.
        enable_debug_plots (bool): If True advanced information for debugging is added to the result plots.
            Default is False.
        min_anomaly_length (int): Minimal number of consecutive anomalies (i.e. data points with an anomaly score above
            the FaultDetector threshold) to define an anomaly event.
        save_dir (Optional[str]): Directory to save the output plots. If not provided, the plots are not saved.
            Defaults to None.
        return_details (bool): If True, return additional in-memory details for UI integration:
            event_data_list, arcana_mean_importance_list and metadata. Defaults to False.

    Returns:
        Tuple(FaultDetectionResult, pd.DataFrame): FaultDetectionResult object with the following DataFrames:

            - predicted_anomalies: DataFrame with a column 'anomaly' (bool).
            - reconstruction: DataFrame with reconstruction of the sensor data with timestamp as index.
            - deviations: DataFrame with reconstruction errors.
            - anomaly_score: DataFrame with anomaly scores for each timestamp.
            - bias_data: DataFrame with ARCANA results with timestamp as index. None if ARCANA was not run.
            - arcana_losses: DataFrame containing recorded values for all losses in ARCANA. None if ARCANA was not run.
            - tracked_bias: List of DataFrames. None if ARCANA was not run.

        and the detected anomaly events as dataframe.

        If return_details=True, returns:
            Tuple(FaultDetectionResult, pd.DataFrame, List[pd.DataFrame], List[pd.Series], dict)
            where metadata currently includes threshold and save_dir information.
    """
    logger.info('Starting Automated Energy Fault Detection and Identification.')
    logger.info('Loading Data...')
    if c2c_dataset and c2c_wind_farm is not None and c2c_dataset_id is not None:
        logger.info(f'Using Care2CompareDataset logic for Wind Farm {c2c_wind_farm}, Dataset {c2c_dataset_id}')
        from energy_fault_detector2.evaluation import Care2CompareDataset
        import sys
        
        # Path to dataset root (e.g. data/CARE_To_Compare)
        c2c_path = Path(csv_data_path).parent.parent.parent
        c2c = Care2CompareDataset(path=c2c_path)
        
        train_data, train_normal_index, test_data, _ = c2c.load_and_format_event_dataset(
            event_id=c2c_dataset_id, 
            index_column='time_stamp', 
            statistics=['avg'], 
            use_readable_columns=True
        )
    else:
        train_data, train_normal_index, test_data = load_train_test_data(csv_data_path=csv_data_path,
                                                                         csv_test_data_path=csv_test_data_path,
                                                                         train_test_column_name=train_test_column_name,
                                                                         train_test_mapping=train_test_mapping,
                                                                         time_column_name=time_column_name,
                                                                         status_data_column_name=status_data_column_name,
                                                                         status_mapping=status_mapping)

    logger.info('Selecting suitable config...')
    
    if c2c_dataset and c2c_wind_farm is not None and c2c_dataset_id is not None:
        config_path = here / 'base_config.yaml'
        config = Config(config_filename=str(config_path))
        c2c.update_c2c_config(config=config, wind_farm=c2c_wind_farm)
        
        # Perform optimization step if needed (usually code size config)
        pca_data = train_data[train_normal_index] if train_normal_index is not None else train_data
        pca_data = pca_data.dropna(axis=1, thresh=int(len(pca_data) * 0.8))
        pca_data = pca_data.fillna(pca_data.mean())
        from sklearn.decomposition import PCA
        pca_code_size = int(PCA(n_components=0.99).fit(pca_data.values).n_components_)
        
        if automatic_optimization:
            logger.info('Optimizing Hyperparameters...')
            autoencoder_params = automatic_hyper_opt(config=config, train_data=train_data,
                                                     normal_index=train_normal_index, pca_code_size=pca_code_size,
                                                     num_trials=10)
        else:
            prepped_train_data, _, _ = FaultDetector(config).preprocess_train_data(sensor_data=train_data,
                                                                                   normal_index=train_normal_index)
            autoencoder_params = {'code_size': pca_code_size, 'layers': [max(prepped_train_data.shape[1], 20),
                                                                         max(int(prepped_train_data.shape[1] / 2), 10),
                                                                         max(int(prepped_train_data.shape[1] / 4), 5),
                                                                         ]}
        config['train']['autoencoder']['params'].update(autoencoder_params)
        
    else:
        config = select_config(train_data=train_data, normal_index=train_normal_index,
                               status_label_confidence_percentage=status_label_confidence_percentage,
                               features_to_exclude=features_to_exclude, angles=angle_features,
                               automatic_optimization=automatic_optimization)

    logger.info('Training a Normal behavior model.')
    if model_name:
        import os
        model_directory = os.path.join('fault_detector_model', model_name)
        anomaly_detector = FaultDetector(config=config, model_directory=model_directory)
        anomaly_detector.fit(sensor_data=train_data, normal_index=train_normal_index, overwrite_models=True)
    else:
        anomaly_detector = FaultDetector(config=config)
        anomaly_detector.fit(sensor_data=train_data, normal_index=train_normal_index, overwrite_models=False)
    logger.info('Evaluating Test data based on the learned normal behavior.')
    prediction_results = anomaly_detector.predict(sensor_data=test_data, root_cause_analysis=False)
    anomalies = prediction_results.predicted_anomalies
    # Find anomaly events
    event_meta_data, event_data_list = create_events(sensor_data=test_data,
                                                     boolean_information=anomalies,
                                                     min_event_length=min_anomaly_length)
    arcana_mean_importance_list = []
    arcana_loss_list = []
    for i in range(len(event_meta_data)):
        logger.info(f'Analyzing anomaly events ({i + 1} of {len(event_meta_data)}).')
        event_data = event_data_list[i]
        arcana_mean_importances, arcana_losses = analyze_event(
            anomaly_detector=anomaly_detector,
            event_data=event_data,
            track_losses=enable_debug_plots)
        arcana_mean_importance_list.append(arcana_mean_importances)
        if len(arcana_losses) > 0:
            arcana_loss_list.append(arcana_losses)
    logger.info('Generating Output Graphics.')
    logger.info(output_info)
    generate_output_plots(anomaly_detector=anomaly_detector, train_data=train_data, normal_index=train_normal_index,
                          test_data=test_data, arcana_losses=arcana_loss_list,
                          arcana_mean_importances=arcana_mean_importance_list,
                          event_meta_data=event_meta_data, save_dir=save_dir)
    if not return_details:
        return prediction_results, event_meta_data

    metadata = {
        'threshold': getattr(anomaly_detector.threshold_selector, 'threshold', None),
        'save_dir': str(save_dir) if save_dir is not None else None,
        'config_seed': getattr(config, 'seed', None),
    }
    return prediction_results, event_meta_data, event_data_list, arcana_mean_importance_list, metadata


def analyze_event(anomaly_detector: FaultDetector, event_data: pd.DataFrame, track_losses: bool
                  ) -> Tuple[pd.Series, pd.DataFrame]:
    """ Runs root cause analysis for detected anomaly events.

    Args:
        anomaly_detector (FaultDetector): trained AnomalyDetector instance.
        event_data (pd.DataFrame): data from a detected anomaly event
        track_losses (bool): If True ARCANA-losses are tracked. 

    Returns:
        importances (pd.Series): Series of importance values for every feature in event_data.
        tracked_losses (pd.DataFrame): Potentially empty DataFrame containing recorded ARCANA losses.
    """
    bias, tracked_losses, _ = anomaly_detector.run_root_cause_analysis(sensor_data=event_data,
                                                                       track_losses=track_losses,
                                                                       track_bias=False)
    importances_mean = calculate_mean_arcana_importances(bias_data=bias)
    return importances_mean, tracked_losses
