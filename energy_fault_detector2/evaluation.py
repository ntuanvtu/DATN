"""Consolidated evaluation module."""

import logging
import warnings
from pathlib import Path
from typing import Iterator, Tuple, List, Union, Dict, Optional, Any

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, accuracy_score, confusion_matrix

from energy_fault_detector2.config import Config
from energy_fault_detector2.utils import deprecate_kwargs, calculate_criticality, download_zenodo_data

logger = logging.getLogger('energy_fault_detector')

# deprecations - map old arg names to new arg names
mapping = {
    "min_fraction_anomalous_timestamps": "min_fraction_anomalous",
    "eventwise_f_score_beta": "reliability_beta",
    "weighted_score_w": "earliness_w",
    "eventwise_f_score_w": "reliability_w"
}


class CAREScore:
    """Calculate the CARE score for early fault-detection algorithms.

    The CARE score combines Coverage, Accuracy, Reliability and Earliness to evaluate early fault-detection performance
    (see CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in Wind Turbine Data,
    https://doi.org/10.3390/data9120138). The goal of the CARE-Score is to evaluate the ability of a given model to
    separate `normal behavior` from `actionable anomalies` (see glossary for definitions), that lead to a fault or
    indicate a fault.

    Usage: 
        For each event in your dataset call `evaluate_event`. Afterward, call `get_final_score` to calculate the
        CARE-score of your model.

    Requirements: 
        For calculating the CARE-Score presence of at least one evaluated `anomaly-event` and at least one
        evaluated `normal event` (see glossary below) is required.

    Glossary:
        - normal behavior: Data points representing expected system behavior.
        - actionable anomaly: Unexpected system behavior where maintenance could prevent a fault.
        - non-actionable anomaly: Neither normal behavior nor actionable anomaly (e.g. turbine shut down due to
          maintenance actions).
        - anomaly event: A sequence labeled with actionable anomalies within the prediction window.
        - normal event: A sequence containing normal behavior within the prediction window.
        - normal_index: Boolean mask separating normal behavior (True) from non-actionable anomaly (False).
        - Coverage: Pointwise F-score on anomaly-events.
        - Accuracy: Accuracy on normal-events.
        - Reliability: Eventwise F-score across evaluated events.
        - Earliness: Weighted score measuring how early an anomaly is detected.
        - criticality: Counting measure applied to the prediction of anomaly detection models.
          Used for criticality-based detection. For a detailed explanation see Algorithm 1 in the paper
          (https://doi.org/10.3390/data9120138).
          Choose a criticality threshold based on application needs: e.g. how many anomalous points need to be observed
          in advance to be actionable? After how many anomalous data points is an anomaly significant?
    """

    @deprecate_kwargs(mapping, prefer="old")
    def __init__(self, coverage_beta: float = 0.5, reliability_beta: float = 0.5, coverage_w: float = 1.,
                 accuracy_w: float = 2., earliness_w: float = 1., reliability_w: float = 1.,
                 criticality_threshold: int = 72, min_fraction_anomalous: float = 0.1,
                 ws_start_of_descend: Tuple[int, int] = (1, 4), anomaly_detection_method: str = 'criticality',
                 *,  # deprecated (keyword-only) names:
                 min_fraction_anomalous_timestamps: float = None, eventwise_f_score_beta: float = None,
                 weighted_score_w: float = None, eventwise_f_score_w: float = None):
        """Initialize CAREScore.

        Args:
            coverage_beta (float): Beta parameter for Coverage (pointwise F-score). Default: 0.5.
            reliability_beta (float): Beta parameter for Reliability (event-wise F-score). Default: 0.5.
            coverage_w (float): Weight for Coverage (point-wise F-Score) in the final CARE-score. Default: 1.0.
            accuracy_w (float): Weight for Accuracy in the final CARE-score. Default: 2.0.
            reliability_w (float): Weight for Reliability (eventwise F-score) in the final CARE-score. Default: 1.0.
            earliness_w (float): Weight for Earliness (weighted score) in the final CARE-score. Default: 1.0.
            anomaly_detection_method (str): Method used to calculate anomaly detection score. Either 'criticality' or
                'fraction'. Default: 'criticality'.
            criticality_threshold (int): Threshold for criticality-based detection. Default: 72.
                If the criticality exceeds this threshold, the event will be detected as an anomaly.
            min_fraction_anomalous (float): Threshold for fraction-based detection. Default: 0.1.
                If the fraction of event data points exceeds this threshold, the event will be detected as an anomaly.
            ws_start_of_descend (Tuple[int, int]): Fraction (numerator, denominator) where weights start to decay for
                the Earliness-Score (weighted score). Default is (1, 4).

        Raises:
            ValueError: If anomaly_detection_method is not 'criticality' or 'fraction'.
        """

        if anomaly_detection_method not in ['criticality', 'fraction']:
            raise ValueError("Anomaly detection method must be either 'criticality' or 'fraction'")

        self.coverage_beta = coverage_beta
        self.reliability_beta = reliability_beta

        self.coverage_w = coverage_w
        self.accuracy_w = accuracy_w
        self.earliness_w = earliness_w
        self.reliability_w = reliability_w

        self.min_fraction_anomalous = min_fraction_anomalous
        self.criticality_threshold = criticality_threshold
        self.anomaly_detection_method = anomaly_detection_method

        self.ws_start_of_descend = ws_start_of_descend

        self._evaluated_events: List[Dict[str, Any]] = []

    @property
    def evaluated_events(self) -> pd.DataFrame:
        """Returns a DataFrame with evaluated events.

        The DataFrame is built from the internal evaluated-events list. If the DataFrame is non-empty,
        an additional column 'anomaly_detected' is computed:

        - If anomaly_detection_method == 'criticality': anomaly_detected = max_criticality >= criticality_threshold
        - Else (fraction-based): anomaly_detected = (tp + fp) / (tp + fp + fn + tn) >= min_fraction_anomalous

        Returns:
            pd.DataFrame: DataFrame containing evaluated event records. Expected columns include:
                - event_id (int)
                - event_label (str)
                - weighted_score (float)
                - max_criticality (float)
                - tp, fp, tn, fn (ints)
                - f_beta_score, accuracy (floats)
                - anomaly_detected (bool) — added as described above.
        """
        df = pd.DataFrame(self._evaluated_events)
        if not df.empty:
            if self.anomaly_detection_method == 'criticality':
                df['anomaly_detected'] = df['max_criticality'] >= self.criticality_threshold
            else:
                df['anomaly_detected'] = (
                    # predicted positive / total event length
                    (df['tp'] + df['fp']) / (df['tp'] + df['fp'] + df['fn'] + df['tn'])
                ) >= self.min_fraction_anomalous
        return df

    def evaluate_event(self, event_start: Union[int, pd.Timestamp], event_end: Union[int, pd.Timestamp],
                       event_label: str, predicted_anomalies: pd.Series, normal_index: Optional[pd.Series] = None,
                       evaluate_until_event_end: Union[str, bool] = False, event_id: Optional[int] = None,
                       ignore_normal_index: bool = False) -> Dict[str, Union[float, int]]:
        """Evaluate the prediction of a fault detection model for a single event.

        If a normal_index is provided, metrics are computed only for timestamps where normal_index is True
        (unless ignore_normal_index is True).

        The argument `evaluate_until_event_end` determines which part of the provided data is used for
        evaluation. It might be useful to set this to True or `anomaly_only` if you expect normal behaviour may change
        after a fault.

        Args:
            event_start (int, pd.Timestamp): Start index/timestamp of the event.
            event_end (int, pd.Timestamp): End index/timestamp of the event.
            event_label (str): True label of the event. This can be either 'anomaly' or 'normal'.
            predicted_anomalies (pd.Series): Boolean pandas series, indicating whether an anomaly was detected.
                Index must match the data type of `event_start` and `event_end`.
            normal_index (pd.Series, optional): Boolean mask marking normal operation (True) vs non-actionable anomaly
                (False). Index must match the data type of `event_start` and `event_end`. Default: None.
            evaluate_until_event_end (str or bool): If True, evaluation is capped at event_end for all events.
                Allowed string values: 'normal_only', 'anomaly_only'. Default: False.
            event_id (int): ID of event. If not specified, a counter is used instead. Defaults to None.
            ignore_normal_index (bool): Whether to ignore the normal index and evaluate all data points in the prediction
                or test dataset. Default False.

        Returns:
            dict: Dictionary with computed metrics, e.g.:
                .. code-block:: python

                    {
                        'event_id': int,
                        'event_label': str,
                        'weighted_score': float,
                        'max_criticality': float,
                        'f_beta_score': float or NaN,
                        'accuracy': float,
                        'tp': int, 'fp': int, 'tn': int, 'fn': int
                    }

        Raises:
            ValueError: If event_label is invalid, evaluate_until_event_end has an unknown value,
                or if no data could be selected for the event.

        Notes:
            - The function sorts inputs by index to ensure alignment.
            - If normal_index is provided, this also influences the criticality calculation: criticality does not change
              if the expected behaviour is not normal.
            - If predicted_anomalies_event is empty, a ValueError is raised.
            - Use evaluate_until_event_end to control whether post-event predictions are considered.
        """

        if event_label not in ['anomaly', 'normal']:
            raise ValueError('Unknown event label (should be either `anomaly` or `normal`')

        if evaluate_until_event_end not in [True, False, 'normal_only', 'anomaly_only', 'True', 'False']:
            raise ValueError(f"Unknown value for `evaluate_until_event_end`. Should be on of: "
                             "{[True, False, 'normal_only', 'anomaly_only', 'True', 'False']}")

        # Sort input series to ensure they align
        predicted_anomalies = predicted_anomalies.sort_index()
        if normal_index is None or ignore_normal_index:
            normal_index = pd.Series([True] * len(predicted_anomalies), index=predicted_anomalies.index)
        else:
            normal_index = normal_index.sort_index()

        # determine data to evaluate
        cap_data = (
            (evaluate_until_event_end in [True, 'True'])
            | (event_label == 'anomaly' and evaluate_until_event_end == 'anomaly_only')
            | (event_label == 'normal' and evaluate_until_event_end == 'normal_only')
        )

        if cap_data:
            predicted_anomalies = predicted_anomalies.loc[:event_end]
            normal_index = normal_index.loc[:event_end]

        # Create the ground truth based on event start and end
        ground_truth = self.create_ground_truth(event_start, event_end, normal_index, event_label)

        # Select data to evaluate
        predicted_anomalies_event = predicted_anomalies.loc[event_start:event_end]
        if predicted_anomalies_event.empty:
            raise ValueError('No event data could be selected.')

        # Calculate metrics
        if event_label == 'anomaly':
            weighted_score_value = self._calculate_weighted_score(event_prediction=predicted_anomalies_event)
        else:
            weighted_score_value = np.nan

        # Calculate max criticality up till fault start (=event end)
        max_criticality = np.max(
            calculate_criticality(anomalies=predicted_anomalies.loc[:event_end],
                                  normal_idx=normal_index.loc[:event_end])
        )

        # We only evaluate predicted anomalies during expected normal operation
        metrics = self._calculate_basic_metrics(
            ground_truth=ground_truth[normal_index],  # What if an event only has anomaly as ground truth label?
            predicted_anomalies=predicted_anomalies[normal_index],
            event_label=event_label
        )

        if event_id is None:
            event_id = len(self._evaluated_events)

        evaluation = {
            'event_id': event_id,
            'event_label': event_label,  # true label
            'weighted_score': weighted_score_value,
            'max_criticality': max_criticality,
            **metrics  # F-score, Accuracy, TP, TN, FN, FP
        }

        # Add evaluation to dataframe
        self._evaluated_events.append(evaluation)

        return evaluation

    def get_final_score(self, event_selection: Optional[List[int]] = None, criticality_threshold: Optional[int] = None,
                        min_fraction_anomalous: Optional[float] = None) -> float:
        """Calculate the CARE-score for selected evaluated events.

        The CARE score combines average Coverage (pointwise F-score for anomaly events), average Earliness (weighted
        score for anomaly events), average Accuracy (for normal events) and Reliability (eventwise F-score) using the
        configured weights.

        - If the average accuracy over all normal events < 0.5, CARE-score = average accuracy over all normal events
          (worse than random guessing).
        - If no anomalies were detected, the CARE-score = 0.
        - Else, the CARE-score is calculated as:

            .. code-block:: text

                ( (average F-score over all anomaly events) * coverage_w
                + (average weighted score over all anomaly events) * weighted_score_w
                + (average accuracy over all normal events) * accuracy_w
                + event wise F-score * eventwise_f_score_w ) / sum_of_weights

        where `sum_of_weights` = coverage_w + weighted_score_w + accuracy_w + eventwise_f_score_w.

        Args:
            event_selection (List[int]): list of event IDs to include. Default: None (use all).
            criticality_threshold (int):  If provided and anomaly_detection_method == 'criticality', override the stored
                threshold for this calculation.
            min_fraction_anomalous (float): If provided and anomaly_detection_method == 'fraction',  override the stored
                min_fraction_anomalous for this calculation.

        Returns:
            float: CARE-score

        Raises:
            ValueError: If the selected events do not contain at least one normal and one anomalous event.
        """

        # Reset threshold if necessary
        if self.anomaly_detection_method == 'criticality' and criticality_threshold:
            self.criticality_threshold = criticality_threshold
        if self.anomaly_detection_method == 'fraction' and min_fraction_anomalous:
            self.min_fraction_anomalous = min_fraction_anomalous

        events_to_evaluate = self._select_events(event_selection)

        if events_to_evaluate['event_label'].nunique() < 2:
            raise ValueError('To calculate the CARE Score, we need at least 1 normal event and 1 anomalous event.')

        if np.sum(events_to_evaluate['anomaly_detected']) == 0:
            logger.info('No anomalies were detected')
            return 0.

        is_anomaly_event = events_to_evaluate['event_label'] == 'anomaly'

        avg_accuracy = events_to_evaluate.loc[~is_anomaly_event, 'accuracy'].mean()
        if avg_accuracy <= 0.5:
            logger.info('Accuracy over all normal events <0.5')
            return avg_accuracy

        avg_f_score = events_to_evaluate.loc[is_anomaly_event, 'f_beta_score'].mean()
        avg_weighted_score = events_to_evaluate.loc[is_anomaly_event, 'weighted_score'].mean()
        eventwise_fscore = self.calculate_reliability(event_selection)

        care_score = (avg_accuracy * self.accuracy_w
                      + avg_weighted_score * self.earliness_w
                      + avg_f_score * self.coverage_w
                      + eventwise_fscore * self.reliability_w)
        sum_of_weights = (self.accuracy_w + self.earliness_w +
                          self.coverage_w + self.reliability_w)
        care_score /= sum_of_weights

        return care_score

    def calculate_avg_coverage(self, event_selection: Optional[List[int]] = None) -> float:
        """Return the average Coverage (pointwise F-score) for anomaly events.

        Args:
            event_selection (list[int], optional): List of event IDs to include.
                Default: None (use all evaluated events).

        Returns:
            float: Mean f_beta_score for selected anomaly events. Returns numpy.nan if no anomaly events are selected.
        """
        events_to_evaluate = self._select_events(event_selection)
        is_anomaly_event = events_to_evaluate['event_label'] == 'anomaly'
        return events_to_evaluate.loc[is_anomaly_event, 'f_beta_score'].mean()

    def calculate_avg_accuracy(self, event_selection: Optional[List[int]] = None) -> float:
        """Return the average Accuracy across normal events.

        Args:
            event_selection (list[int], optional): List of event IDs to include.
                Default: None (use all evaluated events).

        Returns:
            float: Mean accuracy for selected normal events. Returns numpy.nan if no normal events are selected.
        """
        events_to_evaluate = self._select_events(event_selection)
        is_anomaly_event = events_to_evaluate['event_label'] == 'anomaly'
        return events_to_evaluate.loc[~is_anomaly_event, 'accuracy'].mean()

    def calculate_reliability(self, event_selection: Optional[List[int]] = None, **kwargs) -> float:
        """Compute the Reliability (event-wise F-score) for selected events.

        Args:
            event_selection (list[int], optional): List of event IDs to include.
                Default: None (use all evaluated events).
            kwargs: Other keyword args for sklearn's fbeta_score.

        Returns:
            float: Event-wise F-score computed with beta=self.reliability_beta.
                   If there are no positive labels or predictions, sklearn's fbeta_score behavior
                   is controlled by zero_division.
        """
        events_to_evaluate = self._select_events(event_selection)

        return fbeta_score(
            y_true=events_to_evaluate['event_label'] == 'anomaly',
            y_pred=events_to_evaluate['anomaly_detected'],
            beta=self.reliability_beta,
            **kwargs
        )

    def calculate_avg_earliness(self, event_selection: Optional[List[int]] = None) -> float:
        """Return the average Earliness (weighted score) for anomaly events.

        Args:
            event_selection (list[int], optional): List of event IDs to include.
                Default: None (use all evaluated events).

        Returns:
            float: Mean weighted_score for selected anomaly events. Returns numpy.nan if no anomaly events are selected.
        """
        events_to_evaluate = self._select_events(event_selection)
        is_anomaly_event = events_to_evaluate['event_label'] == 'anomaly'
        return events_to_evaluate.loc[is_anomaly_event, 'weighted_score'].mean()

    @staticmethod
    def create_ground_truth(event_start: Union[int, pd.Timestamp], event_end: Union[int, pd.Timestamp],
                            normal_index: pd.Series, event_label: str) -> pd.Series:
        """Create the ground truth labels based on the event_start, event_end, normal_index and event_label.

        Args:
            event_start (int, pd.Timestamp): Start index/timestamp of the event.
            event_end (int, pd.Timestamp): End index/timestamp of the event.
            normal_index (pd.Series): Boolean mask indicating normal samples. Must be indexed compatibly with
                event_start/event_end.
            event_label (str): 'anomaly' or 'normal'. True label indicating the type of the event.

        Returns:
            pd.Series: Boolean series indexed like normal_index. True indicates anomaly (actionable and non-actionable),
                False otherwise.

        Notes:
            - The returned series is sorted by index.
            - If event_label == 'anomaly', values in the interval [event_start:event_end] are set to True.
            - normal_index is inverted to start (anomalies = not normal), then the event window is applied.
        """

        ground_truth = pd.Series(data=~normal_index, index=normal_index.index, name='ground_truth')
        ground_truth = ground_truth.sort_index()
        if event_label == 'anomaly':
            ground_truth.loc[event_start:event_end] = True
        return ground_truth

    def _calculate_basic_metrics(self, ground_truth: pd.Series, predicted_anomalies: pd.Series,
                                 event_label: str) -> Dict[str, float]:
        """Calculates F-Score, accuracy and the confusion matrix counts for the given labels and predictions.

        Args:
            ground_truth (pd.Series): Ground truth labels (False = normal behaviour).
            predicted_anomalies (pd.Series): Boolean predictions (True = anomaly detected).
            event_label (str): 'anomaly' or 'normal'. Determines whether f_beta is computed.

        Returns:
            Dict[str, float]: {
                'f_beta_score': float (or np.nan if not applicable),
                'accuracy': float,
                'tn': int, 'fp': int, 'fn': int, 'tp': int
            }

        Notes:
            - If event_label == 'anomaly', f_beta_score is computed using self.coverage_beta.
            - If ground_truth contains all True values, a UserWarning is emitted because F-score may be degenerate.
        """

        f_score = np.nan
        if event_label == 'anomaly':
            # When only the event is evaluated, the precision is either 0 (none of the data points detected
            # or 1 (at least 1 point detected as anomaly). The recall is the same as accuracy.
            if all(ground_truth):
                warnings.warn('UserWarning: Ill defined anomaly-event, ground truth contains only True values. This can'
                              'lead to degenerated F-Score values.')
            f_score = fbeta_score(y_true=ground_truth, y_pred=predicted_anomalies, beta=self.coverage_beta)

        accuracy = accuracy_score(y_true=ground_truth, y_pred=predicted_anomalies)
        tn, fp, fn, tp = confusion_matrix(y_true=ground_truth, y_pred=predicted_anomalies, labels=[False, True]).ravel()

        return {
            'f_beta_score': f_score,
            'accuracy': accuracy,
            'tn': tn,
            'fp': fp,
            'fn': fn,
            'tp': tp,
        }

    def _calculate_weighted_score(self, event_prediction: pd.Series) -> float:
        """Calculate the weighted score (earliness) for a single event prediction series.

        For each element of event_prediction, this function computes a weight between 0 and 1 which is then multiplied
        with the anomaly prediction of the element. In the end, the weighted score is the normalized sum of weights *
        event_prediction.

        Args:
            event_prediction (pd.Series): Boolean series for the event (sorted chronologically).
                True = anomaly detected, False = normal.

        Returns:
            float: Weighted score for the event; higher means earlier detection.

        Raises:
            ValueError: If ws_start_of_descend is invalid (denominator <= 0 or numerator/denominator >= 1).
        """

        event_length = len(event_prediction)

        numerator, denominator = self.ws_start_of_descend
        if denominator <= 0:
            raise ValueError("ws_start_of_descend denominator must be > 0")
        start_of_descend = numerator / denominator
        if not (0 <= start_of_descend < 1):
            raise ValueError("ws_start_of_descend must satisfy 0 <= numerator/denominator < 1")

        scale = int(denominator)
        scaled_event_length = event_length * scale
        cp = int(scaled_event_length * start_of_descend)

        x_values = np.linspace(0, scale, scaled_event_length)
        weights = np.zeros(scaled_event_length)
        weights[:cp] = scale
        slope = 1 / (1 - start_of_descend)
        offset = scale / (1 - start_of_descend)
        weights[cp:scaled_event_length] = offset - slope * x_values[cp:scaled_event_length]

        final_weights = weights[::scale]
        weights = final_weights / scale

        return np.sum(event_prediction * weights) / np.sum(weights)

    def save_evaluated_events(self, file_path: Union[Path, str]) -> None:
        """Write the evaluated events to a CSV file.

        Args:
            file_path (Path or str): The file path where the evaluated events will be saved.
        """
        self.evaluated_events.to_csv(Path(file_path), index=False)

    def load_evaluated_events(self, file_path: Union[Path, str]) -> None:
        """Load evaluated events from a CSV file and replace the internal evaluated-events list.

        Args:
            file_path (Path or str): The file path from which the evaluated events will be loaded.
        """
        file_path = Path(file_path)
        try:
            self._evaluated_events = pd.read_csv(file_path).to_dict(orient='records')
        except Exception as exc:
            raise ValueError(f"Failed to read evaluated events from {file_path}: {exc}") from exc

    def _select_events(self, event_ids: Optional[List[int]] = None) -> pd.DataFrame:
        """Return a DataFrame of selected evaluated events. The returned DataFrame is a view/copy of the internal data
        (constructed via the evaluated_events property)."""

        if event_ids is None:
            return self.evaluated_events

        return self.evaluated_events[self.evaluated_events['event_id'].isin(event_ids)]


class Care2CompareDataset:
    """Loads the Care to Compare Dataset (accompanying paper https://doi.org/10.3390/data9120138).

    The data can be downloaded either manually from https://doi.org/10.5281/zenodo.14958989 (in this case specify
    `path`) or it can be downloaded automatically by setting download_dataset to True.

    By default, only the averages are read. See statistics argument of the data loading methods.

    Method overview:

        - get_event_info: Returns event info for a given event ID
        - iter_datasets: Reads datasets and yields the resulting training and test DataFrames while iterating over
          event IDs.
        - format_event_dataset: Extracts normal_index from a loaded dataset and returns normal_index and sensor_data.
        - iter_formatted_datasets: Reads datasets, extracts normal_index and yields the resulting train and test
          DataFrames as well as the normal_indexes while iterating over event IDs.
        - load_event_dataset: Reads dataset specified by event_id and returns training and test data.
        - load_and_format_event_dataset: Reads dataset specified by event_id and returns training and test data as well as
          the corresponding normal indexes.
        - iter_train_datasets_per_asset: Reads datasets and yields the resulting training DataFrames while
          iterating over asset IDs and aggregating event IDs for the same assets.
        - update_c2c_config: Updates a specified FaultDetector config based on provided feature descriptions.

    Args:
        path (Path): The directory path where the dataset is located.
        download_dataset (bool): If True the Care to Compare dataset is automatically downloaded and unzipped.
    """

    def __init__(self, path: Union[Path, str] = "./CARE_To_Compare", download_dataset: bool = False) -> None:
        """Initialize the Care2CompareDataset class."""
        if download_dataset:
            logger.info("Downloading CARE to Compare dataset (~5 GB) from zenodo. Depending on your internet "
                        "connection this can take some time. Additionally the downloaded zip-file will be unzipped "
                        "(~20 GB) which can also take longer.")
            path = download_zenodo_data(identifier="10.5281/zenodo.15846963", dest=path, overwrite=True)
        self.path: Path = Path(path)

        self.wind_farms: Dict[str, Path] = {
            'A': self.path / 'Wind Farm A',
            'B': self.path / 'Wind Farm B',
            'C': self.path / 'Wind Farm C',
        }

        self.feature_descriptions: Dict[str, pd.DataFrame] = self._load_feature_descriptions()
        self.event_info_all: pd.DataFrame = self._load_event_info()

    def get_event_info(self, event_id: int) -> pd.Series:
        """Get event info of provided event ID."""
        return self.event_info_all[self.event_info_all['event_id'] == event_id].iloc[0]

    def iter_datasets(self, wind_farm: str = None, test_only: bool = False, statistics: List[str] = None,
                      index_column: str = 'id', use_readable_columns: bool = True) -> Iterator[Tuple]:
        """Iterate over all datasets, optionally for a specific wind farm.

        Args:
            wind_farm (str, optional): Wind farm name. If not provided, all datasets will be loaded.
            test_only (bool, optional): If true, only test dataset will be returned.
            statistics (list[str], optional): describes which statistic features will be selected. Possible statistics
                are 'avg', 'min', 'max' and 'std'. If None are provided it defaults to ['avg'].
            index_column (str): The name of the index column, either 'time_stamp' or 'id'. Defaults to 'id'.
            use_readable_columns (bool): Use human-readable columns based on the feature descriptions. Default: True.

        Yields:
            Iterator[Tuple]: If test_only=False, yields a tuple of train and test data and event id.
                             If test_only=True, yields a tuple of test data and event id.
        """
        # Determine which wind farms to process
        if wind_farm is None:
            wind_farms = self.wind_farms.keys()
        else:
            wind_farms = [wind_farm]

        for wf in wind_farms:
            # Get all event IDs for the specified wind farm
            event_ids = self.event_info_all.loc[self.event_info_all['wind_farm'] == wf, 'event_id'].values
            for event_id in event_ids:
                # Load the dataset for the current event ID
                yield self.load_event_dataset(event_id=event_id,
                                              statistics=statistics,
                                              test_only=test_only,
                                              index_column=index_column,
                                              use_readable_columns=use_readable_columns), event_id

    @staticmethod
    def format_event_dataset(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Splits a given dataset into normal_index and numerical sensor data"""
        normal_index = data['status_type_id'] == 0
        sensor_data = data.drop(['asset_id', 'id', 'time_stamp', 'status_type_id'], axis=1, errors='ignore')
        return sensor_data, normal_index

    def iter_formatted_datasets(self, wind_farm: str = None, test_only: bool = False, statistics: List[str] = None,
                                index_column: str = 'id', use_readable_columns: bool = True) -> Iterator[Tuple]:
        """Iterate over all datasets, optionally for a specific wind farm and format the dataset by splitting it into
        boolean normal_index and numerical sensor data.

        Args:
            wind_farm (str, optional): Wind farm name. If not provided, all datasets will be loaded.
            test_only (bool, optional): If true, only test dataset will be returned.
            statistics (list[str], optional): describes which statistic features will be selected. Possible statistics
                are 'avg', 'min', 'max' and 'std'. If None are provided it defaults to ['avg'].
            index_column (str): The name of the index column, either time_stamp or id. Defaults to 'id'.
            use_readable_columns (bool): Use human-readable columns based on the feature descriptions. Default: True.

        Yields:
            Iterator[Tuple]: If test_only=False, yields a tuple of train_sensor_data, train_normal_index,
                             test_sensor_data, test_normal_index and event id.
                             If test_only=True, yields a tuple of test_sensor_data, test_normal_index and event id.
        """

        for tup in self.iter_datasets(wind_farm=wind_farm, test_only=test_only,
                                      statistics=statistics, index_column=index_column,
                                      use_readable_columns=use_readable_columns):
            if not test_only:
                (x_train, x_test), event_id = tup
                train_sensor_data, train_normal_index = self.format_event_dataset(x_train)
                test_sensor_data, test_normal_index = self.format_event_dataset(x_test)
                yield train_sensor_data, train_normal_index, test_sensor_data, test_normal_index, event_id
            else:
                x_test, event_id = tup
                test_sensor_data, test_normal_index = self.format_event_dataset(x_test)
                yield test_sensor_data, test_normal_index, event_id

    def load_event_dataset(self, event_id: int, test_only: bool = False, statistics: List[str] = None,
                           index_column: str = 'id', use_readable_columns: bool = True
                           ) -> Union[Tuple[pd.DataFrame, pd.DataFrame], pd.DataFrame]:
        """Load train and test datasets for a specific event ID.

        Args:
            event_id (int): The event ID for which to retrieve datasets.
            test_only (bool, optional): If true, only the test dataset will be returned.
            statistics (list[str], optional): describes which statistic features will be selected. Possible statistics
                are 'avg', 'min', 'max' and 'std'. If None are provided it defaults to ['avg'].
            index_column (str): The name of the index column, either time_stamp or id. Defaults to 'id'.
            use_readable_columns (bool): Use human-readable columns based on the feature descriptions. Default: True.

        Returns:
            Union[Tuple[pd.DataFrame, pd.DataFrame], pd.DataFrame]:
                If test_only is False, returns a tuple of training and testing datasets.
                If test_only is True, returns only the test dataset.
        """
        # Load the dataset for the specific event ID
        dataset = self._load_event_dataset(event_id, statistics, index_column=index_column,
                                           use_readable_columns=use_readable_columns)
        # Separate test data
        x_test = dataset[dataset['train_test'] == 'prediction'].drop('train_test', axis=1)
        if test_only:
            return x_test
        # Separate train data
        x_train = dataset[dataset['train_test'] == 'train'].drop('train_test', axis=1)
        return x_train, x_test

    def load_and_format_event_dataset(self, event_id: int, statistics: List[str] = None, test_only: bool = False,
                                      index_column: str = 'id', use_readable_columns: bool = True
                                      ) -> Union[Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series], Tuple[pd.DataFrame, pd.Series]]:
        """Load train and test datasets for a specific event ID and split them up into boolean normal index and
        numerical sensordata

        Args:
            event_id (int): The event ID for which to retrieve datasets.
            test_only (bool, optional): If true, only the test dataset will be returned.
            statistics (list[str], optional): describes which statistic features will be selected. Possible statistics
                are 'avg', 'min', 'max' and 'std'. If None are provided it defaults to ['avg'].
            index_column (str): The name of the index column, either time_stamp or id. Defaults to 'id'.
            use_readable_columns (bool): Use human-readable columns based on the feature descriptions. Default: True.

        Returns:
            Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:

             - If test_only=False, yields a tuple of train_sensor_data, train_status, test_sensor_data and test_status.
             - If test_only=True, yields a tuple of test_sensor_data and test_status.

        """
        tup = self.load_event_dataset(event_id=event_id, test_only=test_only, statistics=statistics,
                                      index_column=index_column, use_readable_columns=use_readable_columns)
        if not test_only:
            train_sensor_data, train_status = self.format_event_dataset(data=tup[0])
            test_sensor_data, test_status = self.format_event_dataset(data=tup[1])
            return train_sensor_data, train_status, test_sensor_data, test_status
        else:
            test_sensor_data, test_status = self.format_event_dataset(data=tup)
            return test_sensor_data, test_status

    def iter_train_datasets_per_asset(self, wind_farm: str = None, statistics: List[str] = None,
                                      index_column: str = 'id', use_readable_columns: bool = True
                                      ) -> Iterator[Tuple[pd.DataFrame, int, List[int]]]:
        """Iterate over all asset IDs to generate a training dataset, optionally for a specific wind farm.

        Args:
            wind_farm (str, optional): Wind farm name. If not provided, all assets will be considered.
            statistics (list[str], optional): describes which statistic features will be selected. Possible statistics
                are 'avg', 'min', 'max' and 'std'. If None are provided it defaults to ['avg'].
            index_column (str): The name of the index column, either time_stamp or id. Defaults to 'id'.
            use_readable_columns (bool): Use human-readable columns based on the feature descriptions. Default: True.

        Yields:
            Iterator[Tuple[pd.DataFrame, int, List[int]]]: Yields a tuple containing the training dataset, asset ID,
                and list of event IDs for this asset.
        """
        # Determine which wind farms to process
        if wind_farm is None:
            wind_farms = self.wind_farms.keys()
        else:
            wind_farms = [wind_farm]

        for wf in wind_farms:
            # Filter events for the current wind farm
            events = self.event_info_all[self.event_info_all['wind_farm'] == wf]
            asset_ids = events['asset_id'].unique()

            for asset_id in asset_ids:
                # Filter events for the current asset ID
                events_asset_id = events[events['asset_id'] == asset_id]
                event_ids = events_asset_id['event_id'].values

                data = []
                for event_id in event_ids:
                    # Load the dataset for the current event ID
                    dataset = self._load_event_dataset(event_id, statistics, index_column=index_column,
                                                       use_readable_columns=use_readable_columns).reset_index()
                    # Separate training data
                    x_train = dataset[dataset['train_test'] == 'train'].drop('train_test', axis=1)
                    data.append(x_train)

                # Yield the concatenated training data along with asset ID and event IDs
                yield pd.concat(data), asset_id, event_ids

    def update_c2c_config(self, config: Config, wind_farm: str, use_readable_columns: bool = True) -> None:
        """Update config based on provided feature descriptions.
        Updates the feature to exclude and angle lists of the data preprocessor steps.

        Args:
            config (Config): Configuration object.
            wind_farm (str): name of wind farm (A, B or C)
            use_readable_columns (bool): Use human-readable columns based on the feature descriptions. Default: True.
        """

        column_map = self._get_column_map(wind_farm)

        def get_columns(feature_description_selection: pd.DataFrame) -> List[str]:
            columns = []
            for _, row in feature_description_selection.iterrows():
                if row.statistics_type == 'average':
                    # in this case the column can be either sensor_i or sensor_i_avg, so we add both
                    if use_readable_columns:
                        columns.append(column_map[row.sensor_name])
                    else:
                        columns.append(row.sensor_name)
                for stat in self._map_statistic_names(stat_names=row['statistics_type'].split(',')):
                    if use_readable_columns:
                        columns.append(column_map[f'{row.sensor_name}_{stat}'])
                    else:
                        columns.append(f'{row.sensor_name}_{stat}')
            return columns

        def merge_unique(base: List[str], to_add: List[str]) -> List[str]:
            """Merge two lists preserving order and removing duplicates."""
            seen = set()
            out: List[str] = []
            for v in (base or []) + (to_add or []):
                if v not in seen:
                    seen.add(v)
                    out.append(v)
            return out

        def find_step(names: List[str]) -> dict | None:
            """Find step by name specification."""
            for s in steps:
                name = s.get('name')
                if name in names:
                    return s
            return None

        feature_descriptions = self.feature_descriptions[wind_farm]
        angles = feature_descriptions.loc[feature_descriptions['is_angle']]
        to_exclude = feature_descriptions.loc[feature_descriptions['is_counter']]

        angle_columns = get_columns(angles)
        to_exclude_columns = get_columns(to_exclude)

        # old:
        dp = config['train'].setdefault('data_preprocessor', {})
        params = dp.get('params')
        steps = dp.get('steps')
        if params:
            params['angles'] = merge_unique(params.get('angles', []), angle_columns)
            params['features_to_exclude'] = merge_unique(params.get('features_to_exclude', []), to_exclude_columns)
        # new
        else:
            angle_step = find_step(['angle_transformer', 'angle_transform'])
            if angle_step is None:
                steps.append({'name': 'angle_transformer', 'params': {'angles': angle_columns}})
            else:
                angle_params = angle_step.setdefault('params', {})
                angle_params['angles'] = merge_unique(angle_params.get('angles', []), angle_columns)
            colsel_step = find_step(['column_selector'])
            if colsel_step is None:
                steps.append({'name': 'column_selector', 'params': {'features_to_exclude': to_exclude_columns}})
            else:
                colsel_params = colsel_step.setdefault('params', {})
                colsel_params['features_to_exclude'] = merge_unique(
                    colsel_params.get('features_to_exclude', []), to_exclude_columns)

        config.update_config(config.config_dict)

    def _get_column_map(self, wind_farm: str) -> Dict[str, str]:
        """Maps anonymized columns to human-readable format using feature descriptions"""

        # base columns
        column_name_map = {c: c for c in ['time_stamp', 'asset_id', 'id', 'status_type_id', 'train_test']}
        for _, row in self.feature_descriptions[wind_farm].iterrows():
            stats = self._map_statistic_names(stat_names=row['statistics_type'].split(','))

            for stat in stats:
                column_name_map[row.sensor_name + '_' + stat] = row.description + ' (' + stat + ')'
            if stats == ['avg']:
                column_name_map[row.sensor_name] = row.description
        return column_name_map

    def _load_event_info(self) -> pd.DataFrame:
        """Load event information from CSV files and add asset ID and wind farm name as columns.

        Returns:
            pd.DataFrame: A DataFrame containing all event information with additional columns.
        """
        event_info_all = []

        # Iterate over each wind farm to load their event info
        for wind_farm in self.wind_farms:
            # Load event information from CSV
            event_info = pd.read_csv(self.wind_farms[wind_farm] / 'event_info.csv', sep=';')
            event_info["event_start"] = pd.to_datetime(event_info["event_start"])
            event_info["event_end"] = pd.to_datetime(event_info["event_end"])
            # Add wind farm name to the DataFrame
            event_info['wind_farm'] = wind_farm

            # rename asset column, so it has the same column name as in the datasets
            event_info.rename(columns={'asset': 'asset_id'}, inplace=True)

            # Collect event information for all wind farms
            event_info_all.append(event_info)
        # Concatenate all event info DataFrames into a single DataFrame
        return pd.concat(event_info_all)

    def _load_feature_descriptions(self) -> Dict[str, pd.DataFrame]:
        """Load feature descriptions from CSV files."""

        feature_descriptions = {}
        for wind_farm in self.wind_farms:
            feature_description = pd.read_csv(self.wind_farms[wind_farm] / 'feature_description.csv', sep=';')
            feature_descriptions[wind_farm] = feature_description
        return feature_descriptions

    def _column_selection(self, wind_farm: str, dataset_path: Path, selected_statistics: List[str] = None) -> List[str]:
        """Create list of columns to read.

        Args:
            wind_farm (str): Name of the wind farm for which columns are selected.
            dataset_path (Path): Path object describing the path to the dataset.
            selected_statistics (List[str], optional): describes which statistic features will be selected.
                Possible statistics are 'avg', 'min', 'max' and 'std'. If None are provided it defaults to ['avg'].

        Returns:
            List of columns names
        """

        if selected_statistics is None:
            selected_statistics = ['average']

        selected_statistics = self._map_statistic_names(stat_names=selected_statistics)

        # read 1 row to get existing columns
        dataset_columns = pd.read_csv(dataset_path, sep=';', nrows=1).columns

        # Base columns to always include
        base_columns = ['id', 'train_test', 'time_stamp', 'asset_id', 'status_type_id']

        # Generate selected columns based on feature descriptions and statistics selection
        selected_columns = base_columns.copy()
        for _, row in self.feature_descriptions[wind_farm].iterrows():
            sensor_name = row['sensor_name']
            for stat in selected_statistics:
                if stat in self._map_statistic_names(stat_names=row['statistics_type'].split(',')):
                    # Include the sensor column if only average is selected
                    if stat == 'avg' and sensor_name in dataset_columns:
                        selected_columns.append(sensor_name)

                    # Include the statistic-specific column if it exists
                    stat_col_name = f"{sensor_name}_{stat}"
                    if stat_col_name in dataset_columns:
                        selected_columns.append(stat_col_name)

        return selected_columns

    @staticmethod
    def _map_statistic_names(stat_names: Union[List[str], str]) -> List[str]:
        """ Maps given statistic_names to a unified stat name, for internal comparisons.

        Args:
            stat_names (Union[List[str], str]): List of statistic names or a single statistic name.

        Returns:
            List[str]: List of unified stat_names
        """
        valid_statistic_mapping = {
            'average': 'avg', 'avg': 'avg',
            'minimum': 'min', 'min': 'min',
            'maximum': 'max', 'max': 'max',
            'std_dev': 'std', 'std': 'std', 'standard_deviation': 'std'
        }
        if isinstance(stat_names, str):
            stat_names = [stat_names]
        try:
            unified_stat_names = [valid_statistic_mapping[stat_name.lower()] for stat_name in stat_names]
        except KeyError:
            raise ValueError('Selected statistics not valid, selected are %s, must be one of %s.',
                             stat_names, list(valid_statistic_mapping.keys()))
        return unified_stat_names

    def _load_event_dataset(self, event_id: int, statistics: List[str] = None, index_column: str = 'id',
                            use_readable_columns: bool = True) -> pd.DataFrame:
        """Returns the dataset for the provided event_id

        Args:
            event_id (int): ID of the event dataset
            statistics (List[str], optional): describes which statistic features will be selected. Possible statistics
                are 'avg', 'min', 'max' and 'std'. If None are provided it defaults to ['avg'].
            index_column (str, optional): Name of the index column. Default is 'id'
            use_readable_columns (bool): Use human-readable columns based on the feature descriptions. Default: True.

        """
        if index_column not in ['id', 'time_stamp']:
            raise ValueError('Index column must be one of [`id`, `time_stamp`].')

        wf = self.event_info_all.loc[self.event_info_all['event_id'] == event_id, 'wind_farm'].iloc[0]
        path = self.wind_farms[wf] / 'datasets' / f'{event_id}.csv'

        selected_columns = self._column_selection(wind_farm=wf, selected_statistics=statistics, dataset_path=path)
        dataset = pd.read_csv(path, sep=';', parse_dates=['time_stamp'], index_col=index_column,
                              usecols=selected_columns, date_format="%Y-%m-%d %H:%M:%S")
        numeric_columns = [col for col in dataset.columns
                           if col not in ['time_stamp', 'asset_id', 'id', 'status_type_id', 'train_test']]
        dataset[numeric_columns] = dataset[numeric_columns].astype(float)

        if use_readable_columns:
            dataset.columns = dataset.columns.map(self._get_column_map(wf))

        return dataset


class PreDistDataset:
    """Loader and preprocessor for the PreDist dataset.

    The data can be downloaded either manually from https://doi.org/10.5281/zenodo.17522254 (in this case specify
    `path`) or it can be downloaded automatically by setting download_dataset to True.

    Args:
        path (Union[str, Path]): Path to the dataset root.
        download_dataset (bool): If True, downloads the PreDist dataset from Zenodo.

    Attributes:
        events (Dict[int, pd.DataFrame): preloaded events dataframe for each manufacturer.
    """

    FAULT_HOURS_AFTER = 24
    FAULT_HOURS_BEFORE = 48

    def __init__(self, path: Union[str, Path], download_dataset: bool = False):
        if download_dataset:
            logger.info("Downloading PreDist dataset from Zenodo (10.5281/zenodo.17522254)...")
            path = download_zenodo_data(identifier="10.5281/zenodo.17522254", dest=path, overwrite=False)

        self.root_path = Path(path)

        # preload events
        self.events: Dict[int, pd.DataFrame] = {
            1: self._load_events(manufacturer=1),
            2: self._load_events(manufacturer=2)
        }

    def _load_events(self, manufacturer: int, filter_efd: bool = True) -> pd.DataFrame:
        """Loads and combines all events from faults.csv and normal_events.csv.

        Args:
            manufacturer (int): Dataset 1 or 2.
            filter_efd (bool): Whether to filter events with efd possible or not. Default: True.

        Returns:
            Events as dataframe, with start and end based on the possible anomaly start and report date for faults and
            based on event start and end for normal events.
        """

        m_path = self.root_path / f"Manufacturer {manufacturer}"

        faults = pd.read_csv(m_path / 'faults.csv', sep=';', parse_dates=[
            'Possible anomaly start', 'Report date', 'Possible anomaly end',
            'Training start', 'Training end'
        ], index_col='Event ID')

        normals = pd.read_csv(m_path / 'normal_events.csv', sep=';', parse_dates=[
            'Event start', 'Event end', 'Training start', 'Training end'
        ], index_col='Event ID')

        if filter_efd:
            # Only filter faults where early fault detection is possible (from a data perspective)
            faults = faults[faults['efd_possible']]

        faults['Event type'] = 'anomaly'
        faults['Event end'] = faults['Report date']  # for easy data selection later on
        normals['Event type'] = 'normal'

        return pd.concat([faults, normals])

    def load_substation_data(self, manufacturer: int, substation_id: int) -> pd.DataFrame:
        """Loads raw CSV, maps string values, and cleans indices."""
        file_path = self.root_path / f"Manufacturer {manufacturer}" / 'operational_data' / f"substation_{substation_id}.csv"
        df = pd.read_csv(file_path, sep=';', index_col='timestamp', parse_dates=['timestamp'], low_memory=False)
        df.index = df.index.tz_localize(None)
        df = df.sort_index()

        # Mapping string values (EIN/AUS) to (1/0)
        val_map = {'EIN': 1, 'AUS': 0}
        status_cols = [c for c in df.columns
                       if any(x in c for x in ['s_hc1_heating_pump_status_setpoint',
                                               's_hc1.2_heating_pump_status',
                                               's_hc1.3_heating_pump_status',
                                               's_hc2_dhw_3-way_valve_status',
                                               's_dhw_3-way_valve_status',
                                               's_hc1.1_heating_pump_status'])]
        for col in status_cols:
            if col in df.columns:
                df[col] = df[col].map(val_map).astype('Int32')

        # Map control unit mode to integer
        mode_map = {'Nacht': -1, 'Standby': 0, 'Tag': 1}
        for col in [c for c in df.columns if 'control_unit_mode' in c]:
            df[col] = df[col].map(mode_map).astype('Int32')

        # Handle noisy outside temperature value for specific substations
        # In these cases, the outside temperature is not known - the sensor value is just noise
        if manufacturer == 2 and substation_id in [18, 61]:
            df = df.drop(columns=['outdoor_temperature'], errors='ignore')

        return df[~df.index.duplicated(keep='first')]

    def create_normal_flag(self, data: pd.DataFrame, manufacturer: int, substation_id: int) -> pd.Series:
        """Create a normal flag based on disturbances, so we can select normal behaviour for training models.

        Args:
            data (pd.DataFrame): Dataframe containing sensor data for a specific substation.
            manufacturer (int): Dataset 1 or 2.
            substation_id (int): ID of the substation to load data from.

        Returns:
            pd.Series: Normal flag (boolean) based on disturbances with the same timestamp index as data.
        """

        dist_path = self.root_path / f"Manufacturer {manufacturer}" / 'disturbances.csv'
        disturbances = pd.read_csv(dist_path, sep=';', parse_dates=['Event start'])
        disturbances = disturbances[disturbances['substation ID'] == substation_id]

        normal_flag = pd.Series(True, index=data.index)

        # 1. Mark known anomalies from events_df
        events_df = self.events[manufacturer]
        anoms = events_df[(events_df['substation ID'] == substation_id) & (events_df['Event type'] == 'anomaly')]
        for _, row in anoms.iterrows():
            # If we do not know when an anomaly started, we mark FAULT_HOURS_BEFORE before report
            start = (row['Possible anomaly start']
                     if pd.notna(row['Possible anomaly start'])
                     else (row['Report date'] - pd.Timedelta(hours=self.FAULT_HOURS_BEFORE)))
            # If anomaly end was not provided, add some time after the fault for maintenance
            # (This does not happen, anomaly end is always provided in this dataset)
            end = (row['Possible anomaly end']
                   if pd.notna(row['Possible anomaly end'])
                   else (row['Report date'] + pd.Timedelta(hours=self.FAULT_HOURS_AFTER)))
            normal_flag.loc[start:end] = False

        # remove faults from disturbances already marked by the events dataframe
        faults_in_disturbances = disturbances[disturbances['type'] == 'fault']
        faults_in_event_data = faults_in_disturbances[faults_in_disturbances['Event start'].isin(anoms['Report date'])]
        disturbances = disturbances[~disturbances.index.isin(faults_in_event_data.index)]

        # 2. Mark disturbances (tasks, activities and remaining faults)
        for _, dist in disturbances.iterrows():
            # round to nearest 10 minutes to match timestamp index of the data
            d_start = dist['Event start'].floor('10min')
            if dist['type'] == 'fault':
                normal_flag.loc[d_start - pd.Timedelta(hours=self.FAULT_HOURS_BEFORE):
                                d_start + pd.Timedelta(hours=self.FAULT_HOURS_AFTER)] = False
            else:  # task/activity: mark the full day as possibly anomalous behaviour
                normal_flag.loc[d_start: d_start.normalize() + pd.Timedelta(days=1)] = False

        return normal_flag

    def get_event_data(self, manufacturer: int, event_id: int, max_training_days: int = 2*365) -> Dict[str, Any]:
        """Extracts training and test slices for a specific event row (fault or normal).
        """

        # get info from event
        event_row = self.events[manufacturer].loc[event_id]
        substation_id = event_row['substation ID']
        train_start = event_row['Training start']
        train_end = event_row['Training end']
        event_end = event_row['Event end']
        event_type = event_row['Event type'].lower()
        anomaly_end = event_row.loc['Possible anomaly end']

        # Max 2 years of training data
        train_start = max(train_start, train_end - pd.Timedelta(days=max_training_days))

        data = self.load_substation_data(manufacturer, event_row['substation ID'])

        # Training data
        train_data = data.loc[train_start:train_end]

        # Test data
        if event_type == 'normal':
            test_data = data.loc[train_end:event_end]
        else:  # anomaly
            # By default, 7 days before report, add 2 days after report for visualisations
            test_data = data.loc[event_end - pd.Timedelta(days=7):anomaly_end + pd.Timedelta(days=2)]
            # Exception: event 67 of manufacturer 1 (3 months)
            if event_id == 67 and manufacturer == 1:
                test_data = data.loc[
                    event_row['Possible anomaly start']:anomaly_end + pd.Timedelta(days=2)
                ]

        # Drop columns that are missing in the evaluation period
        eval_data = test_data.loc[:event_end]
        eval_data = eval_data.dropna(how='all', axis=1)
        train_data = train_data[eval_data.columns]
        test_data = test_data[eval_data.columns]

        # Create normal behaviour indicator
        train_normal_flag = self.create_normal_flag(data=train_data,
                                                    manufacturer=manufacturer,
                                                    substation_id=substation_id)
        test_normal_flag = self.create_normal_flag(data=test_data,
                                                   manufacturer=manufacturer,
                                                   substation_id=substation_id)
        return {
            'train_data': train_data,
            'test_data': test_data,
            'train_normal_flag': train_normal_flag,
            'test_normal_flag': test_normal_flag,
            'event_data': event_row,
        }
