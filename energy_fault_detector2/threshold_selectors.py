"""Consolidated threshold selectors module."""

import logging
from typing import Union, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

# pylint: disable=E0401,E0611
from tensorflow.keras.models import Model as KerasModel
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from energy_fault_detector2.core.threshold_selector import ThresholdSelector

logger = logging.getLogger('energy_fault_detector')
Array1D = Union[np.ndarray, pd.Series]
DataType = Union[np.ndarray, pd.DataFrame]


class QuantileThresholdSelector(ThresholdSelector):
    """Find a threshold by defining a specified quantile of the given anomaly scores.

    Args:
        quantile (float): The quantile of the scores to be computed. Defaults to 0.99.

    Attributes:
        threshold (float): Scores above the threshold are classified as anomalies, while scores below are classified as
            normal.

    Example Configuration:

    .. code-block:: text

        train:
          threshold_selector:
            name: QuantileThresholdSelector
            params:
              quantile: 0.99
    """

    def __init__(self, quantile: float = 0.99):
        super().__init__()

        self.quantile = quantile

    # pylint: disable=attribute-defined-outside-init
    # noinspection PyAttributeOutsideInit
    def fit(self, x: Array1D, y: pd.Series = None) -> 'QuantileThresholdSelector':
        """
        Sets the threshold to the chosen quantile of the provided anomaly scores.

        Args:
            x (Array1D): Array containing calculated anomaly scores.
            y (pd.Series, optional): Labels indicating whether each sample is normal (True) or anomalous (False).
                Optional; if not provided, it is assumed that all data represents normal behavior.

        Returns:
            QuantileThresholdSelector: The instance of this class after setting the threshold.

        Raises:
            Warning: If a suitable threshold cannot be found, the threshold is set to the maximum score.
        """

        if isinstance(x, pd.Series):
            x = x.sort_index().values
        if isinstance(y, pd.Series):
            y = y.sort_index().values

        if y is not None:
            x_ = x[y]
        else:
            x_ = x

        self.threshold = float(np.quantile(x_, self.quantile))

        if self.threshold is None:
            self.threshold = float(np.sort(x)[-1])
            raise Warning('Could not find suitable threshold, `threshold` is set to max score.')
        return self


class FDRSelector(ThresholdSelector):
    """Find a threshold given a target false discovery rate (FDR).

    Args:
        target_false_discovery_rate (float): The target FDR to fit the threshold to. Defaults to 0.2.

    Attributes:
        threshold (float): Scores above the threshold are classified as anomalies, while scores below are classified as
            normal.
        actual_false_discovery_rate_ (float): The actual FDR (the nearest threshold to the target) after fitting.

    Example Configuration:

    .. code-block:: text

        train:
          threshold_selector:
            name: FDRSelector
            params:
              target_false_discovery_rate: 0.2
    """

    def __init__(self, target_false_discovery_rate: float = 0.2):
        super().__init__()

        self.target_false_discovery_rate: float = target_false_discovery_rate

    def fit(self, x: Array1D, y: pd.Series = None) -> 'FDRSelector':
        """Finds a threshold given the specified false discovery rate.

        Args:
            x (Array1D): Array with calculated anomaly scores.
            y (pd.Series, optional): Labels indicating whether each sample is normal (True) or anomalous (False).
                Required for FDR threshold calculation.

        Returns:
            FDRSelector: The instance of this class after fitting the threshold.
        """

        if isinstance(x, pd.Series):
            x = x.sort_index().values
            y = y.sort_index().values

        anomalies = ~y  # anomaly := inverse of normal indices

        self._fdr_selector(x, anomalies)
        return self

    # pylint: disable=attribute-defined-outside-init
    def _fdr_selector(self, scores: np.ndarray, anomalies: np.ndarray):
        """Sets the threshold based on the specified false discovery rate.
        This method uses the unique sorted scores as possible thresholds and loops through
        them to find the correct threshold. The threshold is determined when the false
        discovery rate for a certain threshold exceeds the desired target.

        Note: This function may take a long time to execute if the list of possible thresholds
            is long and the target false discovery rate is low, as the list is sorted from low to high.

        Args:
            scores (np.ndarray): Scores to compare against `self.threshold`.
            anomalies (np.ndarray): Array indicating whether each sample is an actual anomaly.
        """

        if all(anomalies) or all(~anomalies):
            logger.warning('Cannot set suitable threshold, all values are either anomalous or normal,'
                           ' `threshold` is set to max score.')
            self.threshold = float(np.unique(np.sort(scores))[-1])
            return

        possible_thresholds = np.unique(np.sort(scores))

        for threshold in possible_thresholds:
            # detected anomalies:
            detected_anomaly = scores > threshold
            # false positive: detected, not an anomaly
            fp = np.sum(detected_anomaly * (~anomalies))
            # true positive: detected and is an anomaly
            tp = np.sum(detected_anomaly * anomalies)
            # False-Positive-Rate
            # FPR = FP/(TN+FP)
            if (fp+tp) == 0:
                fdr = 1.0
            else:
                fdr = fp/(fp+tp)
            if fdr >= self.target_false_discovery_rate:
                self.actual_false_discovery_rate_ = fdr
                self.threshold = float(threshold)
            else:
                # threshold found, stop
                break

        if self.threshold is None:
            logger.warning('Could not find suitable threshold, `threshold` is set to max score.')
            self.threshold = float(possible_thresholds[-1])


class FbetaSelector(ThresholdSelector):
    """Find a threshold via searching for the optimal fbeta score amongst all options.

    Args:
        beta (float): beta weights the importance between precision and recall in the fbeta score. For example
            beta=2.0 means recall is twice as important as precision and beta=0.5 means the opposite.
            Defaults to 0.5.
        eps (float): small number, to ensure the optimal threshold is just below the anomaly score resulting in the optimal
            fbeta score.
        quantile (float): optional parameter that can introduce score smoothing. This parameter specifies a quantile which
            is used during self.fit to neglect all normal anomaly-scores that are greater than the quantile of all
            normal anomaly-scores. It must be a float between 0 and 1, where 1 practically disables the score smoothing.

    Attributes:
        threshold (float): scores above the threshold is classified as anomaly, below is classified as normal.

    Configuration example:

    .. code-block:: text

        train:
          threshold_selector:
            name: FbetaSelector
            params:
              beta: 0.5
              eps: 0.000001
              quantile: 1.

    """

    def __init__(self, beta: float = 0.5, eps: float = 1e-6, quantile: float = 1.):
        super().__init__()

        self.beta = beta
        self.eps = eps
        if quantile > 1 or quantile < 0:
            msg = f'Quantile has to be a float between 0 and 1, not {quantile}. Score smoothing will be disabled '
            msg += f'now by setting quantile=1.'
            logger.warning(msg)
            self.quantile = 1.
        self.quantile = quantile
        self.threshold = None

    def fit(self, x: Array1D, y: pd.Series = None) -> 'FbetaSelector':
        """Selects a threshold based on fbeta-scores.

        Args:
            x (Array1D): numpy array or pandas Series with calculated anomaly scores
            y (pd.Series): series of labels indicating whether sample is normal (True) or anomalous (False)
                Required for F_beta Threshold!
        """

        if isinstance(x, (pd.Series, pd.DataFrame)):
            x = x.sort_index().values
        if isinstance(y, pd.Series):
            y = y.sort_index().values

        anomalies = ~y  # anomaly := inverse of normal indices
        selection = self.mark_normal_outliers(anomaly_score=x, normal_index=y)
        self._f_beta_selector(x[selection], anomalies=anomalies[selection])
        return self

    # pylint: disable=attribute-defined-outside-init
    def _f_beta_selector(self, scores: np.ndarray, anomalies: np.ndarray) -> None:
        """Sets the threshold such that the F-beta score is maximized for given scores (probabilities)
        and true anomalies.

        If for some reason the precision/recall curve could not be calculated the threshold
        is set to the maximum score.

        Args:
            scores (np.ndarray): scores to compare to ``self.threshold``.
            anomalies (np.ndarray): whether the sample is an actual anomaly.
        """

        if all(anomalies) or all(~anomalies):
            logger.warning('Cannot set suitable threshold, all values are either anomalous or normal,'
                           ' `threshold` is set to max score.')
            self.threshold = float(np.unique(np.sort(scores))[-1])
            return

        try:
            precision, recall, thresholds = precision_recall_curve(y_true=anomalies, y_score=scores)
            f_scores = np.zeros_like(precision)  # Initialize f_scores to zero
            # Calculate F-scores, avoiding division by zero
            for i in range(len(precision)):
                if precision[i] == 0 or recall[i] == 0:
                    f_scores[i] = 0  # Set F-score to 0 if precision or recall are 0 (ill-defined)
                else:
                    f_scores[i] = (
                            (1 + self.beta ** 2) * precision[i] * recall[i]
                            / (self.beta ** 2 * precision[i] + recall[i])
                    )

            max_score_idx = np.argmax(np.nan_to_num(f_scores))
            self.threshold = float(thresholds[max_score_idx] - self.eps)
            logger.info('Best F_%s score: %.3f, threshold: %.2f', self.beta, f_scores[max_score_idx], self.threshold)
        except Exception as e:
            logger.warning('Could not find suitable threshold, `threshold` is set to max score: %s.', str(e))
            self.threshold = float(np.unique(np.sort(scores))[-1])

    def mark_normal_outliers(self, anomaly_score: np.ndarray, normal_index: np.ndarray) -> np.array:
        """ Marks all elements of anomaly_score that are normal according to normal_index which have an anomaly_score
        that is above the 99% quantile of all normal anomaly_scores

        Args:
            anomaly_score (np.ndarray): array containing a time series of anomaly scores.
            normal_index (np.ndarray): boolean values indicating whether an element of anomaly_score is normal or not

        Notes:
            If precision/recall cannot be calculated, the threshold is set to the maximum score.

        Returns:
            selection (np.array): Boolean array which is true for all samples that are either normal and below quantile
                or not normal.
        """
        if not hasattr(self, 'quantile'):
            # backwards compatibility
            self.quantile = 1.

        quantile = np.quantile(anomaly_score[normal_index], q=self.quantile)
        all_scores_compared = anomaly_score < quantile
        selection = np.logical_or(all_scores_compared, ~normal_index)
        return selection


class RegressionNN:
    """ Simple neural network (NN) with one hidden layer of shape (input_dim, size) used for regression.
    It uses ReLU-activation and the Adam Optimizer

    Args:
        Args:
        size (int): Hyperparameter determining the size of the hidden layer of the NN.
        learning_rate (float): Hyperparameter for the learning rate of the optimizer during training.
        batch_size (int): Number of samples per gradient update.
        early_stopping (bool): If True, the early stopping callback will be used in the fit method. Early stopping will
            interrupt the training procedure before the last epoch is reached if the loss is not improving.
            The exact time of the interruption is based on the patience parameter.
        patience (int): Parameter for early stopping. If early stopping is used, the training will end if more than
            `patience` epochs in a row have not shown an improved loss.
        validation_split (float): Fraction of the training data to be used as validation data (between 0 and 1).
    """
    def __init__(self, size: int, learning_rate: float, batch_size: int, early_stopping: bool, patience: int,
                 validation_split: float):
        self.size = size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.model = None
        self.fit_history = None
        self.validation_split = validation_split
        if early_stopping and self.validation_split > 0:
            self.callbacks = [
                EarlyStopping(monitor='val_loss', min_delta=1e-4, patience=patience, restore_best_weights=True)
            ]
        else:
            self.callbacks = None

    def create_model(self, input_dimension) -> None:
        """"Creates a keras model of a dense autoencoder with one hidden layer. """
        inputs = Input(shape=(input_dimension,))
        hidden_layer = Dense(self.size, activation="relu")(inputs)
        outputs = Dense(1, activation="linear")(hidden_layer)
        self.model = KerasModel(inputs=inputs, outputs=outputs)
        optimizer = Adam(learning_rate=self.learning_rate)
        self.model.compile(optimizer=optimizer, loss="mean_squared_error")

    def fit(self, x: np.array, y: np.array, epochs: int, verbose: int = 0) -> None:
        """ Fits the neural network model to the training data.

        Args:
            x (np.array): Training input data.
            y (np.array): Training targets (one-dimensional).
            epochs (int): Number of epochs for the NN training.
            verbose: determines the amount of console output of the NN training: 0=silent, 1=progress bar,
                2=one line per epoch
        """
        if self.model is None:
            self.create_model(x.shape[1])
        self.fit_history = self.model.fit(
            x, y, batch_size=self.batch_size, epochs=epochs,
            verbose=verbose, callbacks=self.callbacks, validation_split=self.validation_split
        )

    def predict(self, x: np.array, verbose: int = 0) -> np.ndarray:
        """ Predicts outcomes based on input data using the trained neural network model.

        Args:
            x (np.array): Input data for predictions.
            verbose: determines the amount of console output of the NN training: 0=silent, 1=progess bar,
                    2=one line per epoch

        Returns:
            np.ndarray: Predicted values from the neural network.
        """
        return self.model.predict(x=x, verbose=verbose)


class AdaptiveThresholdSelector(ThresholdSelector):
    """ Adaptive threshold calculation based on NN regression and mutual information.

    Args:
        gamma (float): Determines the sensitivity; added to the SVR model output (the expected anomaly score).
        nn_size (int): NN hyperparameter determining the size of the hidden layer of the NN.
        nn_epochs (int): NN hyperparameter for the number of epochs during training.
        nn_learning_rate (float): NN hyperparameter for the learning rate of the optimizer during training.
        nn_batch_size (int): Number of samples per gradient update.
        smoothing_parameter (int): Parameter for score smoothing; determines the length of segments in the
            smoothing function. A value of 1 practically disables smoothing (default is 1).
        early_stopping (bool): If True, the early stopping callback will be used in the fit method.
        patience (int): Parameter for early stopping. If early stopping is used, training will end if more than
            `patience` epochs in a row have not shown an improved loss. (default is 3)
        verbose (int): Determines the amount of console output during training:
            0=silent, 1=progress bar, 2=one line per epoch.


    Configuration example:

    .. code-block:: text

        train:
          threshold_selector:
            name: AdaptiveThresholdSelector
            params:
              gamma: 0.2
              nn_size: 10
              nn_epochs: 100
              nn_learning_rate: 0.001
              nn_batch_size: 128
              smoothing_parameter: 3
              early_stopping: True
              patience: 3
              verbose: 0
    """

    def __init__(self, gamma: float = 0.2, nn_size: int = 10, nn_epochs: int = 300, nn_learning_rate: float = 0.001,
                 nn_batch_size: int = 128, smoothing_parameter: int = 1, early_stopping: bool = True, patience: int = 3,
                 validation_split: float = 0.25, verbose: int = 0):
        super().__init__()
        self.gamma = gamma
        self.nn_epochs = nn_epochs
        self.validation_split = validation_split
        self.nn_model = RegressionNN(size=nn_size, learning_rate=nn_learning_rate, batch_size=nn_batch_size,
                                     early_stopping=early_stopping, patience=patience,
                                     validation_split=self.validation_split)
        self.smoothing_parameter = smoothing_parameter
        self.verbose = verbose

    # noinspection PyMethodOverriding
    def fit(self, scaled_ae_input: DataType, anomaly_score: Array1D, normal_index: pd.Series = None
            ) -> 'AdaptiveThresholdSelector':
        """Trains an NN model with the autoencoder input as input and the corresponding anomaly_score as targets.

        Args:
            scaled_ae_input (DataType): Standardized sensor data (autoencoder input).
            anomaly_score (Array1D): Anomaly scores based on deviations of the autoencoder.
            normal_index (pd.Series, optional): Labels indicating whether each sample is normal (True) or anomalous
                (False). Optional; if not provided, assumes all data represents normal behavior.

        Returns:
            AdaptiveThresholdSelector: The instance of this class after fitting the model.
        """

        if isinstance(anomaly_score, pd.Series) or isinstance(anomaly_score, pd.DataFrame):
            anomaly_score = anomaly_score.sort_index()
        else:
            anomaly_score = pd.Series(data=anomaly_score, index=normal_index.index)
        if isinstance(normal_index, pd.Series):
            normal_index = normal_index.sort_index()
        if isinstance(scaled_ae_input, pd.DataFrame):
            scaled_ae_input = scaled_ae_input.sort_index()
        else:
            scaled_ae_input = pd.DataFrame(data=scaled_ae_input, index=normal_index.index)

        if normal_index is not None:
            scaled_ae_input = scaled_ae_input[normal_index].copy()
            anomaly_score = anomaly_score[normal_index].copy()
        if self.smoothing_parameter == 1:
            self.nn_model.fit(x=scaled_ae_input.values, y=anomaly_score.values, epochs=self.nn_epochs,
                              verbose=self.verbose)
        else:
            index, smooth_score = self._smooth_anomaly_score(anomaly_score)
            self.nn_model.fit(x=scaled_ae_input.loc[index].values, y=smooth_score.values, epochs=self.nn_epochs)
        return self

    # noinspection PyMethodOverriding
    def predict(self, x: Array1D, scaled_ae_input: DataType) -> Tuple[np.ndarray, np.ndarray]:
        """Predicts the status (normal or anomalous) of each sample based on the trained NN model.

        Args:
            x (Array1D): Anomaly scores based on deviations of the autoencoder.
            scaled_ae_input (DataType): Standardized sensor data (autoencoder input).

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing a boolean array indicating the predicted status of each
                sample and the corresponding adaptive thresholds.
        """
        self.threshold = (self.nn_model.predict(x=scaled_ae_input, verbose=self.verbose) + self.gamma).reshape(-1)
        return x > self.threshold, self.threshold

    def _smooth_anomaly_score(self, anomaly_score: Union[pd.DataFrame, pd.Series]) -> tuple:
        """ This function divides anomaly_score into segments of length self.smoothing_parameter. It then computes
        the average for each segment and returns the timeseries of averages where the first timestamp of each segment is
        used to represent the segment.

        Args:
            anomaly_score (Union[pd.DataFrame, pd.Series]): A time series of anomaly scores.

        returns:
            index: pandas DataFrame index containing every first timestamp of each segment.
            mean_anomaly_score: pandas Series containing the average of each segment with an integer index.
        """
        index = anomaly_score.index[::self.smoothing_parameter].copy()
        mean_anomaly_score = anomaly_score.groupby(np.arange(len(anomaly_score)) // self.smoothing_parameter).mean()
        return index, mean_anomaly_score
