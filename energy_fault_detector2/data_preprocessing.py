"""Consolidated data preprocessing module."""

import logging
import warnings
from abc import ABC
from collections import Counter, defaultdict
from typing import Dict, Optional, List, Any, Union, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted

from energy_fault_detector2.core import DataTransformer
from energy_fault_detector2.core.save_load_mixin import SaveLoadMixin

logger = logging.getLogger('energy_fault_detector')


class LowUniqueValueFilter(DataTransformer):
    """Removes features with low unique values or high fraction of zeroes.

    Features are dropped if they have fewer unique values than `min_unique_value_count` or if the fraction of zeroes
    exceeds `max_col_zero_frac`.

    Args:
        min_unique_value_count (int): Minimum number of unique values a feature should have. Default: 2.
            If set to 2, only constant features are dropped.
        max_col_zero_frac (float): Maximum fraction of zeroes a column may contain. Default: 1.0

    Attributes:
        feature_names_in_ (list): List of column names in input.
        n_features_in_ (int): Number of columns in input.
        feature_names_out_ (list): List of column names to keep after filtering.
        columns_dropped_ (list): List of columns that were dropped during filtering.
    """

    def __init__(self, min_unique_value_count: int = 2, max_col_zero_frac: float = 1.0):
        super().__init__()

        self.min_unique_value_count: int = min_unique_value_count
        self.max_col_zero_frac: float = max_col_zero_frac

    # pylint: disable=attribute-defined-outside-init
    # noinspection PyAttributeOutsideInit
    def fit(self, x: pd.DataFrame, y: Optional[np.array] = None) -> 'LowUniqueValueFilter':
        """Fit the LowUniqueValueFilter to the data.

        This method evaluates the features based on the number of unique values and the fraction of zeroes, and
        determines which features to keep.

        Args:
            x (pd.DataFrame): The input data with features.
            y (Optional[np.array]): The target data (not used).

        Returns:
            LowUniqueValueFilter: The fitted filter instance.
        """

        self.feature_names_in_ = x.columns.to_list()
        self.n_features_in_ = len(x.columns)

        original_columns = x.columns
        counts = x.nunique()
        low_unique_count = counts[counts < self.min_unique_value_count].index
        x = x.drop(low_unique_count, axis=1)

        zero_pct_per_column = (x == 0).mean(axis=0)
        columns_to_drop = zero_pct_per_column[zero_pct_per_column > self.max_col_zero_frac].index
        x = x.drop(columns_to_drop, axis=1)

        self.columns_dropped_ = [col for col in original_columns if col not in x.columns]
        self.feature_names_out_ = x.columns.to_list()

        return self

    # pylint: disable=attribute-defined-outside-init
    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Transform the data by selecting only the features that are kept.

        Args:
            x (pd.DataFrame): The input data.

        Returns:
            pd.DataFrame: The transformed data with only selected features.
        """

        check_is_fitted(self)

        x = x[self.feature_names_out_]
        return x

    # pylint: disable=attribute-defined-outside-init
    def inverse_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform does nothing - since the columns dropped are not reconstructed."""
        return x

    def get_feature_names_out(self, input_features=None) -> List[str]:
        """Returns the list of feature names in the output."""
        check_is_fitted(self)
        return self.feature_names_out_


# noinspection PyAttributeOutsideInit
class DuplicateValuesToNan(DataTransformer):
    """Replaces duplicate values with NaN.

    In many data sets, zero can mean NaN, so we replace these duplicated values if they continue over
    `n_max_duplicates` times. The class can also be used for other values to replace.

    Example:

    .. code-block:: text

        value_to_replace = 0
        n_max_duplicates = 2
        Input: [0, 0, 0, 1, 2, 1, 3, 5, 1, 0, 0, 0, 0, 0, 7]
        Output: [0, 0, np.nan, 1, 2, 1, 3, 5, 1, 0, 0, np.nan, np.nan, np.nan, 7]

    Args:
        value_to_replace: The value to replace with NaN (default: 0.).
        n_max_duplicates: The maximum number of duplicates allowed before replacing with NaN (default: 144).
        features_to_exclude: List of features to not transform. Defaults to None.
            Some sensors simply do not change for a while and that is ok.

    Attributes:
        feature_names_in_: list of column names in input.
        feature_names_out_: list of columns in output.
    """

    def __init__(self, value_to_replace: float = 0., n_max_duplicates: int = 144,
                 features_to_exclude: List[str] = None):
        """
        Initialize the DuplicateValuesToNan transformer.

        Args:
            value_to_replace: The value to replace with NaN (default: 0.).
            n_max_duplicates: The maximum number of duplicates allowed before replacing with NaN (default: 144).
        """
        super().__init__()
        self.value_to_replace = value_to_replace
        self.n_max_duplicates = n_max_duplicates
        self.features_to_exclude: List[str] = features_to_exclude if features_to_exclude is not None else []

    def fit(self, x: Union[np.array, pd.DataFrame], y: Optional[np.array] = None) -> 'DuplicateValuesToNan':
        """
        Set feature names in and out.

        Args:
            x: The input data as a numpy array or pandas DataFrame.
            y: The target data as a numpy array (optional).

        Returns:
            self: The fitted DuplicateValuesToNan transformer.
        """
        self.feature_names_in_ = x.columns.to_list()
        self.feature_names_out_ = x.columns.to_list()

        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        Replace any value that is duplicated more than `self.n_max_duplicates` with NaN.

        Args:
            x: The input data as a pandas DataFrame.

        Returns:
            The transformed data with duplicate values replaced with NaN.
        """
        check_is_fitted(self)

        to_replace: pd.DataFrame = (x == self.value_to_replace)

        for column in x.columns:
            if column in self.features_to_exclude:
                # Skip excluded features
                to_replace[column] = False
                continue

            # Create a boolean mask to identify consecutive duplicates
            mask = x[column] != x[column].shift(1)
            # Use cumulative sum to assign a unique ID to each consecutive group
            groups = mask.cumsum()
            # create counter for each group
            counter = groups.groupby(groups).cumcount()
            # update mask to replace values
            to_replace[column] = to_replace[column] & (counter >= self.n_max_duplicates)

        x_ = x.copy()
        x_[to_replace] = np.nan

        return x_

    def inverse_transform(self, x: Union[np.array, pd.DataFrame]) -> pd.DataFrame:
        """Not implemented for data replacer (not useful)"""
        return x

    def get_feature_names_out(self, input_features=None) -> List[str]:
        """Returns the list of feature names in the output."""
        check_is_fitted(self)
        return self.feature_names_out_


# noinspection PyAttributeOutsideInit
class DataClipper(DataTransformer):
    """Clip data to remove outliers.

    Args:
        lower_percentile (float): The lower percentile for clipping (default: 0.01).
        upper_percentile (float): The upper percentile for clipping (default: 0.99).
        features_to_exclude (List[str] | None): Column names that should not be clipped.
        features_to_clip (List[str] | None): Column names that should be clipped (mutually exclusive with
            features_to_exclude).

    Configuration example:

        .. code-block:: text

            train:
              data_clipping:
                lower_percentile: 0.001
                upper_percentile: 0.999
                  features_to_exclude:
                    - do_not_clip_this_feature
    """

    def __init__(self, lower_percentile: float = 0.01, upper_percentile: float = 0.99,
                 features_to_exclude: Optional[List[str]] = None, features_to_clip: Optional[List[str]] = None) -> None:

        super().__init__()
        if features_to_clip is not None and features_to_exclude is not None:
            raise ValueError('Only one of features_to_clip or features_to_exclude can be specified.')
        if not (0.0 <= lower_percentile <= 1.0) or not (0.0 <= upper_percentile <= 1.0):
            raise ValueError('Percentiles must be within [0, 1].')
        if lower_percentile >= upper_percentile:
            raise ValueError('lower_percentile must be strictly less than upper_percentile.')

        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.feature_to_exclude: Optional[List[str]] = features_to_exclude
        self.features_to_clip: Optional[List[str]] = features_to_clip

    def fit(self, x: pd.DataFrame, y: Optional[np.array] = None) -> 'DataClipper':
        """Set feature names in and out."""
        if not isinstance(x, pd.DataFrame):
            raise TypeError('DataClipper.fit expects a pandas DataFrame.')
        self.feature_names_in_ = x.columns.to_list()
        self.feature_names_out_ = x.columns.to_list()
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """
        Clips the data to remove outliers, excluding angles.

        Args:
            x (pd.DataFrame): The input DataFrame.

        Returns:
            pd.DataFrame: The clipped DataFrame.
        """

        check_is_fitted(self)

        # Select feature to clip
        x_ = x.copy()
        if self.feature_to_exclude is not None:
            selected_features = [col for col in x_.columns if col not in self.feature_to_exclude]
        elif self.features_to_clip is not None:
            selected_features = [col for col in x_.columns if col in self.features_to_clip]
        else:
            # Clip all numeric columns
            selected_features = x_.columns.tolist()

        # Exclude non-numeric columns
        x_numeric = x_[selected_features].select_dtypes(include=np.number)

        if x_numeric.shape[1] == 0:
            logger.debug('DataClipper.transform: no numeric columns selected; returning input unchanged.')
            return x_

        # Clip the data using the specified percentiles
        x_clipped = x_numeric.clip(
            x_numeric.quantile(self.lower_percentile),
            x_numeric.quantile(self.upper_percentile),
            axis=1
        )

        # Update the original DataFrame with the clipped values
        x_[x_clipped.columns] = x_clipped

        return x_

    def inverse_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Not implemented for data clipper (not useful)"""
        return x

    def get_feature_names_out(self, input_features=None) -> List[str]:
        """Returns the list of feature names in the output."""
        check_is_fitted(self)
        return self.feature_names_out_


class CounterDiffTransformer(DataTransformer):
    """
    Transform monotonic counter columns into per-sample increments (default) or per-second rates (if compute_rate=True),
    handling resets/rollovers and masking long time gaps.

    It handles counter resets/rollovers and optionally masks values after large time gaps, which helps avoid misleading
    diffs/rates caused by missing data.

    Args:
        counters: List of counter column names to transform.
        compute_rate: If True, output per-second rates (increment / dt). If False (default),
            output per-sample increments.
        reset_strategy: One of {'zero', 'rollover', 'nan', 'auto'}:

            - 'zero' (default): if diff < 0, treat as reset-to-zero; increment = current_value.
            - 'rollover': if diff < 0, increment = current_value + (rollover_value - previous_value).
            - 'nan': if diff < 0, set increment to NaN.
            - 'auto': use 'rollover' if rollover_values contains the counter; otherwise 'zero'.

        rollover_values: Optional mapping counter -> known max value (used by 'rollover' or 'auto').
        small_negative_tolerance: Treat small negative diffs (``abs(diff) <= tol``) as 0 (noise). Default: 0.0.
        fill_first: One of {'nan', 'zero'}. How to fill the first sample where diff is undefined.
        keep_original: If True, keep original counters alongside new outputs. If False, drop them.
        gap_policy: One of {'mask', 'ignore'}:

            - 'mask' (default): set output to NaN for rows where time delta > threshold.
            - 'ignore': do nothing special for large gaps.

        max_gap_seconds: Explicit threshold (in seconds) for gap masking. If provided, overrides
            max_gap_factor.
        max_gap_factor: If max_gap_seconds is None, use threshold = factor * median(dt).
            Default is 3.0.

    Notes:
        - A DatetimeIndex is required if compute_rate=True or gap_policy='mask'.
        - The inverse_transform is a no-op and returns the input unchanged.

    Examples:
        - Diffs: [0, 1, 3, 0 (reset), 2] -> [NaN|0, 1, 2, 0|NaN, 2]
        - Rates: increment / dt (in seconds), with large-gap rows optionally masked to NaN.
    """

    def __init__(
        self,
        counters: List[str],
        compute_rate: bool = False,
        reset_strategy: str = "zero",
        rollover_values: Optional[Dict[str, float]] = None,
        small_negative_tolerance: float = 0.0,
        fill_first: str = "nan",
        keep_original: bool = False,
        gap_policy: str = "mask",
        max_gap_seconds: Optional[float] = None,
        max_gap_factor: float = 3.0,
    ) -> None:
        super().__init__()
        self.counters = counters or []
        self.compute_rate = compute_rate
        self.reset_strategy = reset_strategy
        self.rollover_values = rollover_values or {}
        self.small_negative_tolerance = float(small_negative_tolerance)
        self.fill_first = fill_first
        self.keep_original = keep_original
        self.gap_policy = gap_policy
        self.max_gap_seconds = max_gap_seconds
        self.max_gap_factor = float(max_gap_factor)

    def fit(self, x: pd.DataFrame, y: Optional[pd.Series] = None) -> "CounterDiffTransformer":
        """Validate inputs and compute output schema.

        This method validates the time index (when needed), stores the list of counters that are
        present in the input, and computes the output column layout such that transform() can
        reproduce the same order deterministically.

        Args:
            x: Input DataFrame. Requires a DatetimeIndex if compute_rate=True or gap_policy='mask'.
            y: Unused. Present for estimator interface compatibility.

        Returns:
            self

        Raises:
            ValueError: If a DatetimeIndex is required but missing or non-monotonic.
        """
        self.feature_names_in_ = x.columns.to_list()
        self.n_features_in_ = len(x.columns)

        # DatetimeIndex is required for rates or for gap masking
        if self.compute_rate or self.gap_policy == "mask":
            if not isinstance(x.index, pd.DatetimeIndex):
                raise ValueError(
                    "CounterDiffTransformer: DatetimeIndex required (rate or gap masking)."
                )
            if not x.index.is_monotonic_increasing:
                raise ValueError("CounterDiffTransformer: index must be monotonic increasing.")

        # Keep only counters present in the DataFrame
        self.counters_ = [c for c in self.counters if c in self.feature_names_in_]

        # Determine output suffix
        self.output_suffix_ = "_rate" if self.compute_rate else "_diff"

        # Compose output feature order
        new_cols = [f"{c}{self.output_suffix_}" for c in self.counters_]
        if self.keep_original:
            # Append new output columns after all original features
            self.feature_names_out_ = list(self.feature_names_in_) + new_cols
        else:
            # Keep non-counter features first, then the new output columns
            others = [col for col in self.feature_names_in_ if col not in self.counters_]
            self.feature_names_out_ = others + new_cols

        # Track columns dropped when keep_original is False (for introspection/testing)
        self.columns_dropped_ = [] if self.keep_original else [c for c in self.counters_]
        return self

    def _time_deltas_seconds(self, x: pd.DataFrame) -> Optional[pd.Series]:
        """Compute per-row time delta in seconds, or None if not needed.

        Returns NaN for the first row and when dt is 0 seconds (zero dt is masked to NaN to avoid
        division by zero for rate calculations).

        Args:
            x: Input DataFrame.

        Returns:
            A Series of dt seconds aligned to x.index, or None if neither rate nor masking is used.

        Raises:
            ValueError: If a DatetimeIndex is required but missing or non-monotonic.
        """
        if not (self.compute_rate or self.gap_policy == "mask"):
            return None
        if not isinstance(x.index, pd.DatetimeIndex):
            raise ValueError("CounterDiffTransformer: DatetimeIndex required for rate or gap masking.")
        if not x.index.is_monotonic_increasing:
            raise ValueError("CounterDiffTransformer: index must be monotonic increasing.")

        # Create a series of timestamps to keep the original index for alignment
        dt = pd.Series(x.index, index=x.index).diff().dt.total_seconds()
        # Prevent division by zero when computing rates
        dt = dt.mask(dt == 0, np.nan)
        return dt

    def _gap_threshold(self, dt: pd.Series) -> Optional[float]:
        """Compute the gap masking threshold in seconds, or None if masking disabled.

        Args:
            dt: Series of time deltas in seconds.

        Returns:
            Threshold in seconds or None if masking is not applicable. If max_gap_seconds is given,
            it is used; otherwise threshold = max_gap_factor * median(dt). If median is not finite
            or <= 0, returns None and masking is effectively disabled.
        """
        if self.gap_policy != "mask" or dt is None:
            return None
        if self.max_gap_seconds is not None:
            return float(self.max_gap_seconds)

        med = float(np.nanmedian(dt.values)) if len(dt) else np.nan
        if not np.isfinite(med) or med <= 0:
            return None
        return self.max_gap_factor * med

    def _compute_increment(
        self,
        s: pd.Series,
        strategy: str,
        rollover_value: Optional[float],
    ) -> pd.Series:
        """Compute per-sample increment for a counter series with reset handling.

        This applies the selected reset strategy to negative diffs and also clamps small negative
        diffs (within small_negative_tolerance) to zero to mitigate minor noise/clock skew.

        Args:
            s: Input counter Series.
            strategy: Reset strategy ('zero', 'rollover', 'nan', 'auto').
            rollover_value: Known rollover maximum (used by 'rollover' or 'auto').

        Returns:
            Series of increments aligned to s.index, with the first element filled according to
            fill_first ('zero' or 'nan').

        Raises:
            ValueError: If series contains non-numeric values (excluding existing NaNs),
                or if strategy is 'rollover' but rollover_value is None,
                or if an unknown reset strategy is provided.
        """
        # Try to coerce to numeric; if this introduces new NaNs (beyond existing ones), error out
        v = pd.to_numeric(s, errors="coerce")
        if v.isna().sum() > s.isna().sum():
            raise ValueError(
                "CounterDiffTransformer: non-numeric values found in counter series. "
                "Ensure all counter values are numeric or NaN."
            )
        prev = v.shift(1)
        diff = v.diff()

        # Clamp small negative diffs to zero (treat as noise)
        if self.small_negative_tolerance > 0:
            small_neg = (diff < 0) & ((-diff) <= self.small_negative_tolerance)
            diff = diff.mask(small_neg, 0.0)

        neg_mask = diff < 0

        # Map 'auto' to a concrete strategy
        if strategy == "auto":
            strategy = "rollover" if rollover_value is not None else "zero"

        if strategy == "nan":
            inc = diff.mask(neg_mask, np.nan)
        elif strategy == "zero":
            # Treat reset-to-zero as increment equals current value
            inc = diff.where(~neg_mask, v)
        elif strategy == "rollover":
            if rollover_value is None:
                # Explicit 'rollover' requires a value.
                raise ValueError(
                    "CounterDiffTransformer: rollover strategy requires a rollover_value for the "
                    f"counter '{s.name}'. Use reset_strategy='auto' to fallback to 'zero' when not provided."
                )
            # Add the wrapped amount: current + (rollover - previous)
            inc = diff.where(~neg_mask, v + (rollover_value - prev))
        else:
            raise ValueError(f"CounterDiffTransformer: unknown reset_strategy '{strategy}'")

        return inc

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Transform counters into diffs or rates, with optional gap masking.

        For each configured counter:
          1) Compute per-sample increment with reset handling.
          2) If compute_rate=True, divide by dt seconds.
          3) If gap_policy='mask', set values to NaN where dt > gap_threshold.

        Args:
            x: Input DataFrame. Requires a DatetimeIndex if compute_rate=True or gap_policy='mask'.

        Returns:
            A DataFrame with transformed columns appended (if keep_original=True) or replacing the
            original counters (if keep_original=False). Column order matches fit()'s schema.

        Raises:
            ValueError: If DatetimeIndex is required but missing or non-monotonic.
        """
        check_is_fitted(self)
        x_ = x.copy()

        dt = self._time_deltas_seconds(x_)
        gap_thr = self._gap_threshold(dt) if dt is not None else None

        new_cols = {}
        for c in self.counters_:
            increment = self._compute_increment(
                x_[c], strategy=self.reset_strategy, rollover_value=self.rollover_values.get(c)
            )
            series = (increment / dt) if self.compute_rate and dt is not None else increment

            # Ensure first sample respects fill_first setting
            series.iloc[0] = 0.0 if self.fill_first == "zero" else np.nan

            # Mask large gaps for both diffs and rates to avoid misleading values
            if gap_thr is not None:
                series = series.mask(dt > gap_thr)

            new_cols[f"{c}{self.output_suffix_}"] = series

        # Attach new columns
        for name, col in new_cols.items():
            x_[name] = col

        # Optionally remove original counter columns
        if not self.keep_original:
            x_ = x_.drop(columns=self.counters_, errors='ignore')

        # Reorder to the schema established during fit
        x_ = x_[self.feature_names_out_]
        return x_

    def inverse_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """If original counter columns are present, drop the derived columns and restore original feature order.
        Otherwise, returns the input as is.

        Args:
            x: Input DataFrame.

        Returns:
            The input DataFrame unchanged.
        """
        check_is_fitted(self)
        x_ = x.copy()
        orig_counters_present = all(c in x_.columns for c in self.counters_)
        if orig_counters_present:
            if all(col in x_.columns for col in self.feature_names_in_):
                x_ = x_[self.feature_names_in_]
            return x_
        return x

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Return the output feature names determined in fit().

        Args:
            input_features: Unused. Present for compatibility with sklearn API.

        Returns:
            List of output column names.
        """
        check_is_fitted(self)
        return self.feature_names_out_


class ColumnSelector(DataTransformer):
    """Class for selecting columns, using the provided list of features to exclude/drop and the fraction of NaNs.

    Args:
        max_nan_frac_per_col: maximum fraction of NaN values allowed per column. Defaults to 0.05.
            If the fraction exceeds max_nan_frac_per_col, the column is dropped.
        features_to_exclude: columns to drop (case-insensitive).
        features_to_select: columns to keep (case-insensitive). Mutually exclusive with features_to_exclude.

    Attributes:
        feature_names_in_: list of column names in input.
        n_features_in_: number of columns in input.
        feature_names_out_: list of column names to keep / selected.
        columns_dropped_: list of columns that were dropped.
    """

    def __init__(
        self,
        max_nan_frac_per_col: float = 0.05,
        features_to_exclude: Optional[List[str]] = None,
        features_to_select: Optional[List[str]] = None,
    ):
        super().__init__()
        if features_to_exclude is not None and features_to_select is not None:
            raise ValueError("Only one of features_to_exclude or features_to_select can be specified.")
        if not (0.0 <= max_nan_frac_per_col <= 1.0):
            raise ValueError("max_nan_frac_per_col must be within [0, 1].")
        self.max_nan_frac_per_col: float = max_nan_frac_per_col
        self.features_to_exclude: List[str] = features_to_exclude if features_to_exclude is not None else []
        self.features_to_select: Optional[List[str]] = features_to_select

    # pylint: disable=attribute-defined-outside-init
    # noinspection PyAttributeOutsideInit
    def fit(self, x: pd.DataFrame, y: Optional[np.array] = None) -> 'ColumnSelector':
        """Find columns to keep for training

        Args:
            x: data to filter based on NaN fractions
            y: target variable, currently unused.
        """

        self.feature_names_in_ = x.columns.to_list()
        self.n_features_in_ = len(x.columns)

        # If features_to_select is provided - ignore upper/lower case
        if self.features_to_select is not None:
            select_lower = [f.lower() for f in self.features_to_select]
            keep_cols = [col for col in x.columns if col.lower() in select_lower]
            x_transformed = x[keep_cols]
        else:
            # drop features to exclude - ignore upper/lower case
            to_drop = [col for col in x.columns if col.lower() in
                       [excluded_feature.lower() for excluded_feature in self.features_to_exclude]
                       ]
            x_transformed = x.drop(to_drop, axis=1, errors='ignore')

        # drop columns which have more than max_nan_frac_per_col relative NaN frequency
        empty_percentage = x_transformed.isnull().mean(axis=0)
        empty_cols = empty_percentage[empty_percentage >= self.max_nan_frac_per_col].index
        x_transformed = x_transformed.drop(empty_cols, axis=1)

        # select relevant numeric columns and set attribute for transform
        self.feature_names_out_ = x_transformed.columns.to_list()
        self.columns_dropped_ = x.columns.difference(x_transformed.columns).to_list()

        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Drop columns from dataframe x."""

        check_is_fitted(self)

        # It is possible that new data misses some columns, which were present in training data, if this is the case
        # transformation is not possible.
        missing_columns = set(self.feature_names_out_) - set(x.columns)
        if len(missing_columns) > 0:
            raise ValueError(
                'ColumnSelector: There are columns missing in the prediction data, which were present in'
                ' the training data. Missing columns: '
                f"{', '.join(sorted(missing_columns))}. New models need to be trained!"
            )

        x = x[self.feature_names_out_]  # ensure ordering
        return x

    def inverse_transform(self, x: np.array) -> pd.DataFrame:
        """Inverse transform does nothing in case of column selector - since the columns dropped are
        not reconstructed."""
        return x

    def get_feature_names_out(self, input_features=None) -> List[str]:
        """Returns the list of feature names in the output."""
        check_is_fitted(self)
        return self.feature_names_out_


class AngleTransformer(DataTransformer):
    """Transforms features containing angles to their sine and cosine values.
    Currently, assumes all angles are in degrees.

    Attributes:
        angles: List of feature names (str) which are angles that need to be transformed.
        trust_bad_angles: If True angle features that neither suit the value range (-180, 180) nor (0, 360) will be
            transformed the same way as valid angles. If False, out of range angle features will be dropped.
    """

    def __init__(self, angles: List[str] = None, trust_bad_angles: bool = False):
        super().__init__()
        self.angles: List[str] = angles if angles is not None else []
        self.trust_bad_angles = trust_bad_angles

    # pylint: disable=attribute-defined-outside-init
    # noinspection PyAttributeOutsideInit
    def fit(self, x: Union[np.array, pd.DataFrame], y: Optional[np.array] = None) -> 'AngleTransformer':
        """Sets feature names in and out and detects value ranges of angle features."""

        self.feature_names_in_ = x.columns.to_list()
        self.n_features_in_ = len(x.columns)

        features_out = [col for col in x.columns if col not in self.angles]
        angle_features = []
        invalid_range_features = []
        ranges = {}
        for col in self.angles:
            if col in self.feature_names_in_:
                min_val = x[col].min()
                max_val = x[col].max()
                if -180 <= min_val < 0 <= max_val <= 180:
                    ranges[col] = (-180, 180)
                elif 0 <= min_val and max_val <= 360:
                    ranges[col] = (0, 360)
                else:
                    if self.trust_bad_angles:
                        logger.info('Angle feature %s does not fit both valid angle ranges (-180, 180) or (0, 360). '
                                    'However, the trust bad angles setting is enabled, thus out of range values will '
                                    'be adjusted to the range (0, 360)' % col)
                        features_out.extend([f'{col}_sine', f'{col}_cosine'])
                        ranges[col] = (0, 360)
                        angle_features.extend([col])
                        invalid_range_features.extend([col])
                        continue
                    else:
                        logger.info('Angle feature %s does not fit both valid angle ranges (-180, 180) or (0, 360). '
                                    'Thus it will be dropped.' % col)
                        angle_features.extend([col])  # add it to angle_features so that it can be removed in transform
                        invalid_range_features.extend([col])
                        continue

                features_out.extend([f'{col}_sine', f'{col}_cosine'])
                angle_features.extend([col])

        self.feature_names_out_ = features_out
        self.angles_features_ = angle_features
        self.ranges_ = ranges
        self.invalid_range_features_ = invalid_range_features
        return self

    # pylint: disable=attribute-defined-outside-init
    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Transforms the angle angles to sine and cosine values."""
        check_is_fitted(self)
        x_ = x.copy()
        return self._convert_angles(x_, self.angles_features_, self.invalid_range_features_)

    # pylint: disable=attribute-defined-outside-init
    def inverse_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Get the angles based on their sine values and drop the sine/cosine values.
        NOTE: if sine/cosine values are out of possible range (-1, 1), values below -1 are set to -1
        and values above 1 to 1.
        """

        for col in self.angles_features_:
            if col in self.invalid_range_features_ and not self.trust_bad_angles:
                # Invalid range features will not be part of the dataset after transform if the user does not trust bad
                # angles. So these features will be skipped
                continue
            sine = x[f'{col}_sine'].copy()
            cosine = x[f'{col}_cosine'].copy()

            sine[sine < -1] = -1
            sine[sine > 1] = 1
            cosine[cosine < -1] = -1
            cosine[cosine > 1] = 1

            x[col] = np.nan
            x[col] = np.arctan2(sine, cosine) * 180 / np.pi  # maps to -180, 180
            if self.ranges_[col] == (0, 360):
                x.loc[x[col] < 0, col] = x.loc[x[col] < 0, col] + 360

            x = x.drop([f'{col}_sine', f'{col}_cosine'], axis=1)

        if self.trust_bad_angles:
            x_inv = x[self.feature_names_in_]
        else:
            x_inv = x[[feature for feature in self.feature_names_in_ if feature not in self.invalid_range_features_]]
        return x_inv

    def _convert_angles(self, data: pd.DataFrame, angle_columns: List[str], invalid_range_features: List[str],
                        degrees: bool = True):
        """ Converts angles into continuous sine and cosine features.
        Note that in case of out of range angles values and the trust bad angles option being enabled, the sine / cosine
        transform will work just fine, there is no need to convert out of range values using modulo because of the
        periodicity at play in sine and cosine.
        """
        if degrees:
            constant = np.pi / 180
        else:
            constant = 1.

        for col in angle_columns:
            valid_range = col not in invalid_range_features
            valid_for_conversion = valid_range or (not valid_range and self.trust_bad_angles)
            if valid_for_conversion:
                data[f'{col}_sine'] = np.sin(data[col] * constant)
                data[f'{col}_cosine'] = np.cos(data[col] * constant)
            data = data.drop(col, axis=1)
        return data

    def get_feature_names_out(self, input_features=None) -> List[str]:
        """Returns the list of feature names output by the angle transformation step."""
        check_is_fitted(self)
        return self.feature_names_out_


class DataPreprocessor(Pipeline, SaveLoadMixin):
    STEP_REGISTRY = {
        'duplicate_to_nan': DuplicateValuesToNan,
        'column_selector': ColumnSelector,
        'low_unique_value_filter': LowUniqueValueFilter,
        'angle_transformer': AngleTransformer,
        'counter_diff_transformer': CounterDiffTransformer,
        'simple_imputer': SimpleImputer,
        'standard_scaler': StandardScaler,
        'minmax_scaler': MinMaxScaler,
    }

    NAME_ALIASES: Dict[str, str] = {
        "angle_transform": "angle_transformer",
        "counter_diff": "counter_diff_transformer",
        "counter_diff_transform": "counter_diff_transformer",
        "standardize": "standard_scaler",
        "standard": "standard_scaler",
        "standardscaler": "standard_scaler",
        "minmax": "minmax_scaler",
        "imputer": "simple_imputer",
        "duplicate_value_to_nan": "duplicate_to_nan",
        "duplicate_values_to_nan": "duplicate_to_nan",
    }

    def __init__(self, steps: Optional[List[Dict[str, Any]]] = None, **params: Any) -> None:
        """A data preprocessing pipeline that allows for configurable steps based on the extended pipeline.

        If both steps and legacy params are provided, steps take precedence and a warning is emitted.
        When neither steps nor legacy params are provided, a default "old-style" pipeline is created which removes
        features that are constant or just binary and contain more 5% missing values. Afterward, remaining missing
        values are imputed with the mean and the features are scaled with the StandardScaler.

        Args:
            steps: Optional list of step specifications. Each item is a dict with:

                - name: registered step name (see STEP_REGISTRY).
                - enabled: optional bool (default True).
                - params: dict of constructor arguments for the step.
                - step_name: optional explicit pipeline name (defaults to name).

            **params: Legacy parameters used when steps is None (see _legacy_keys()).

        Notes:
            Enforced ordering in steps mode:

              1) NaN introducing steps first (DuplicateValuesToNan, CounterDiffTransformer),
              2) ColumnSelector (if present),
              3) Other steps
              4) SimpleImputer placed before scaler (always present; mean strategy by default),
              5) Scaler always last (StandardScaler by default).

        Configuration example:

            .. code-block:: text

                train:
                  data_preprocessor:
                    steps:
                    - name: column_selector
                      params:
                        max_nan_frac_per_col: 0.05
                        features_to_exclude: ['exclude_this_feature']
                    - name: counter_diff_transformer
                      step_name: counter_flow
                      params:
                        counters: ['flow_total_m3']
                        compute_rate: True
                        fill_first: 'zero'
                    - name: counter_diff_transformer
                      step_name: counter_energy
                      params:
                        counters: ['energy_total_kwh']
                        compute_rate: False
                        fill_first: 'zero'
                        reset_strategy: 'rollover',
                        rollover_values:
                          'energy_total_kwh': 100000.0
        """

        self.steps_spec_: Optional[List[Dict[str, Any]]] = steps
        self.params_: Dict[str, Any] = dict(params)

        if steps is not None and len(steps) > 0:
            # Warn if legacy params are present alongside steps.
            legacy_keys = set(self._legacy_keys())
            legacy_used = [k for k in self.params_.keys() if k in legacy_keys]
            if legacy_used:
                warnings.warn(
                    f"DataPreprocessor: 'steps' provided; legacy params are ignored: {legacy_used}",
                    UserWarning
                )
            built_steps = self._build_from_steps_spec()
        else:
            # Build the default or legacy pipeline. If params is empty, defaults are applied.
            built_steps = self._build_from_legacy()

        super().__init__(steps=built_steps)
        # Ensure pandas output for supported transformers.
        self.set_output(transform="pandas")

    def inverse_transform(self, x: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Inverse-transform scaler and angles (other transforms are not reversed).

        Args:
            x: The transformed data.

        Returns:
            DataFrame with inverse scaling and angle back-transformation.
        """
        # Find scaler by type
        scaler_key, _ = self._find_step_by_type((StandardScaler, MinMaxScaler))
        x_ = self.named_steps[scaler_key].inverse_transform(x.copy())
        x_ = pd.DataFrame(data=x_, columns=self.named_steps[scaler_key].get_feature_names_out())

        # AngleTransformer supports inverse_transform; apply if present.
        angle_key, _ = self._find_step_by_type((AngleTransformer,))
        if angle_key is not None:
            x_ = self.named_steps[angle_key].inverse_transform(x_)

        # Keep original index (important for time series).
        if isinstance(x, pd.DataFrame):
            x_.index = x.index
        return x_

    # pylint: disable=arguments-renamed
    def transform(self, x: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Apply pipeline steps to the input DataFrame.

        Args:
            x: Input DataFrame.

        Returns:
            DataFrame with the same index as input.
        """
        x_ = super().transform(X=x.copy())
        return pd.DataFrame(data=x_, columns=self.get_feature_names_out(), index=x.index)

    # pylint: disable=arguments-renamed
    def fit_transform(self, x: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Fit and transform in one step.

        Args:
            x: Input DataFrame.

        Returns:
            Transformed DataFrame with the same index as input.
        """
        super().fit(X=x)
        return self.transform(x)

    def _find_step_by_type(self, types: Tuple[type, ...]) -> Tuple[Optional[str], Optional[object]]:
        """Return the (step name, estimator) of the first step matching any of the given types."""
        for name, est in self.named_steps.items():
            if isinstance(est, types):
                return name, est
        return None, None

    @staticmethod
    def _legacy_keys() -> List[str]:
        """Return the list of supported legacy parameter keys."""
        return [
            "angles",
            "imputer_strategy",
            "imputer_fill_value",
            "scale",
            "include_column_selector",
            "features_to_exclude",
            "max_nan_frac_per_col",
            "include_low_unique_value_filter",
            "min_unique_value_count",
            "max_col_zero_frac",
            "include_duplicate_value_to_nan",
            "value_to_replace",
            "n_max_duplicates",
            "duplicate_features_to_exclude",
            "counter_columns_to_transform",
        ]

    def _normalize_name(self, name: str) -> str:
        """Normalize a user-provided step name to a canonical registry key."""
        return self.NAME_ALIASES.get(name, name)

    @staticmethod
    def _validate_singletons(steps_spec: List[Dict[str, Any]]) -> None:
        """Ensure only one instance of selected steps is present (enabled ones)."""
        singleton_names = {
            "angle_transformer",
            "column_selector",
            "low_unique_value_filter",
            "simple_imputer",
            # scaler handled separately (standard_scaler/minmax_scaler) in your code
        }
        counts: List[Tuple[str, int]] = []
        for name in singleton_names:
            n = sum(1 for s in steps_spec if s.get("enabled", True) and s.get("name") == name)
            if n > 1:
                counts.append((name, n))
        if counts:
            raise ValueError(
                "Each of these steps may appear at most once: "
                f"{[n for n, _ in counts]}. Found duplicates: {counts}"
            )

    def _build_from_legacy(self) -> List:
        """Build pipeline from legacy parameters (old behavior + enforced ordering).

        Steps:
            0. (optional) Replace any consecutive duplicate zero-values (or another value) with NaN. This step should be
                used if 0 can also represent missing values in the data.
            1. (optional) Normalize counters to differences.
            2. (optional) Column selection: A ColumnSelector object filters out columns/features with too many NaN values.
            3. (optional) Low unique value filter: Remove columns/features with a low number of unique values or
                high fraction of zeroes. The high fraction of zeros setting should be used if 0 can also represent missing
                values in the data.
            4. (optional) Features containing angles are transformed to sine/cosine values.
            5. Imputation with sklearn's SimpleImputer
            6. Scaling: Apply either sklearn's StandardScaler or MinMaxScaler.

        Use legacy parameters passed via **params. If empty, defaults are used.
            - angles: List of angle features for transformation. Default: None (skipped).
            - imputer_strategy: Strategy for imputation ('mean', 'median', 'most_frequent', 'constant'). Default: 'mean'.
            - imputer_fill_value: Value to fill for imputation (if imputer_strategy=='constant').
            - scale: Type of scaling ('standardize' or 'normalize'). Default: 'standardize'.
            - include_column_selector: Whether to include the column selector step. Default: True.
            - features_to_exclude: ColumnSelector option, list of features to exclude from processing.
            - max_nan_frac_per_col: ColumnSelector option, max fraction of NaN values allowed per column. Default: 0.05.
            - include_low_unique_value_filter: Whether to include the low unique value filter step. Default: True.
            - min_unique_value_count: Minimum number of unique values for low unique value filter. Default: 2.
            - max_col_zero_frac: Maximum fraction of zeroes for low unique value filter. Default: 1.0.
            - include_duplicate_value_to_nan: Whether to include the duplicate value replacement step. Default: False.
            - value_to_replace: Value to replace with NaN (if using duplicate value replacement). Default: None.
            - n_max_duplicates: Max number of consecutive duplicates to replace with NaN. Default: 144.
            - counter_columns_to_transform: List of counters to normalize to differences. Default: None (skipped).

        Returns:
            List of (name, estimator) tuples for the pipeline.
        """
        steps: List = []
        params = self.params_

        # 0. Replace any consecutive duplicate zero-values (or another value) with NaN.
        if params.get("include_duplicate_value_to_nan", False):
            steps.append(
                (
                    "value_to_nan",
                    DuplicateValuesToNan(value_to_replace=params.get("value_to_replace", 0),
                                         n_max_duplicates=params.get("n_max_duplicates", 144),
                                         features_to_exclude=params.get("duplicate_features_to_exclude")),
                )
            )
        # 1. (optional) Normalize counters to differences.
        counter_cols = params.get("counter_columns_to_transform", [])
        if len(counter_cols) > 0:
            steps.append(
                (
                    "counter_diff",
                    CounterDiffTransformer(
                        counters=counter_cols,
                        compute_rate=False,
                        reset_strategy="zero",
                        rollover_values=None,
                        small_negative_tolerance=0.0,
                        fill_first="nan",
                        keep_original=False,
                        gap_policy="mask",
                        max_gap_seconds=None,
                        max_gap_factor=3.0,
                    ),
                )
            )
        # 2. ColumnSelector (default enabled)
        if params.get("include_column_selector", True):
            steps.append(
                (
                    "column_selector",
                    ColumnSelector(max_nan_frac_per_col=params.get("max_nan_frac_per_col", 0.05),
                                   features_to_exclude=params.get("features_to_exclude")),
                )
            )
        # 3. Optional value filters and angle transforms (before imputer)
        if params.get("include_low_unique_value_filter", True):
            steps.append(
                (
                    "low_unique_value_filter",
                    LowUniqueValueFilter(
                        min_unique_value_count=params.get("min_unique_value_count", 2),
                        max_col_zero_frac=params.get("max_col_zero_frac", 1.0),
                    ),
                )
            )
        # 4. Apply optional angle transformations
        angles = params.get("angles", [])
        if len(angles) > 0:
            steps.append(("angle_transform", AngleTransformer(angles=angles)))
        # 5. Impute missing values with SimpleImputer
        steps.append(
            (
                "simple_imputer",
                SimpleImputer(
                    strategy=params.get("imputer_strategy", "mean"),
                    fill_value=params.get("imputer_fill_value", None),
                ).set_output(transform="pandas"),
            )
        )
        # 6. Scale data
        scale = params.get("scale", "standardize")
        scaler = (
            StandardScaler(with_mean=True, with_std=True)
            if scale in ["standardize", "standard", "standardscaler"]
            else MinMaxScaler(feature_range=(0, 1))
        )
        steps.append(("scaler", scaler))
        return steps

    def _build_from_steps_spec(self) -> List:
        """Build pipeline from steps specification (preferred mode) with enforced ordering.

        Each step has the following keys:
          - name: registered step name (see STEP_REGISTRY).
          - enabled: optional, defaults to True.
          - params: dict of constructor parameters for the step.
          - step_name: optional explicit pipeline key (defaults to name).

        Returns:
            List of (name, estimator) tuples for the pipeline.

        Raises:
            ValueError: If a step lacks 'name' or references an unknown step.
        """
        self._validate_step_spec_keys(self.steps_spec_)
        # Filter disabled steps first to simplify ordering.
        enabled_spec = [s for s in self.steps_spec_ if s.get("enabled", True)]
        self._validate_singletons(enabled_spec)
        ordered_spec = self._order_steps_spec(enabled_spec)
        # Assign unique step names for duplicates or missing step_name
        ordered_spec = self._assign_unique_step_names(ordered_spec)

        steps: List = []
        scaler_defined = False
        scaler_names = {"standard_scaler", "minmax_scaler"}
        scaler_idx = None
        for step_idx, spec in enumerate(ordered_spec):
            name = spec.get("name")
            if name is None:
                raise ValueError("Each step spec requires a 'name'.")
            if name in scaler_names:
                scaler_defined = True
                scaler_idx = step_idx
            params = spec.get("params", {})
            cls = self.STEP_REGISTRY.get(name)
            if cls is None:
                raise ValueError(f"Unknown step name '{name}'. Register it in STEP_REGISTRY.")
            estimator = cls(**params)
            step_name = spec.get("step_name", name)
            steps.append((step_name, estimator))

        # Ensure an Imputer exists and is placed before the scaler.
        if not any(n == "simple_imputer" for n, _ in steps):
            default_imputer = SimpleImputer(strategy="mean").set_output(transform="pandas")
            # Insert before scaler if scaler already present; else append.
            if scaler_idx is not None:
                steps.insert(scaler_idx, ("simple_imputer", default_imputer))
            else:
                steps.append(("simple_imputer", default_imputer))

        # Ensure a scaler exists and is last. If missing, add StandardScaler by default.
        if not scaler_defined:
            steps.append(("scaler", StandardScaler(with_mean=True, with_std=True)))

        return steps

    def _order_steps_spec(self, steps_spec: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize ordering rules for a steps specification.

        Rules:
          - NaN introducing steps first (DuplicateValuesToNan and CounterDiffTransformer)
          - ColumnSelector (if present).
          - Other steps
          - Any imputer placed at the end, before scaler. If no imputer was defined, the SimpleImputer with imputation
            strategy 'mean' is added.
          - Scaler last (if present). If no scaler is added, the StandardScaler with default values is added.

        Args:
            steps_spec: List of step dictionaries.

        Returns:
            Reordered list of step dictionaries.
        """
        # Normalize names to canonical keys for grouping
        for s in steps_spec:
            s["name"] = self._normalize_name(s.get("name"))

        # Separate groups by type for easy reassembly.
        column_selector = [s for s in steps_spec if s.get("name") == "column_selector"]
        low_unique_value_filter = [s for s in steps_spec if s.get("name") == "low_unique_value_filter"]
        duplicates = [s for s in steps_spec if s.get("name") == "duplicate_to_nan"]
        counter = [s for s in steps_spec if s.get("name") == "counter_diff_transformer"]
        imputer = [s for s in steps_spec if s.get("name") == "simple_imputer"]
        scaler_names = {"standard_scaler", "minmax_scaler"}
        scalers = [s for s in steps_spec if s.get("name") in scaler_names]
        if len(scalers) > 1:
            raise ValueError("Only one scaler can be used, two found in the steps specification: ."
                             f"{scalers}")
        others = [
            s for s in steps_spec
            if s.get("name") not in {
                "column_selector", "duplicate_to_nan", "counter_diff_transformer", "simple_imputer",
                "low_unique_value_filter",
            } | scaler_names
        ]

        # Keep 'others' in their original relative order.
        ordered = []
        # can add NaN avalues or add new features that may be constant
        ordered.extend(duplicates)
        ordered.extend(counter)
        # drop columns based on the values (NaNs, no variance)
        ordered.extend(column_selector)
        ordered.extend(low_unique_value_filter)
        # other transformations
        ordered.extend(others)
        # end with imputation and scaling
        ordered.extend(imputer)  # may be empty; scaler gets default added later if missing
        ordered.extend(scalers)  # may be empty; scaler gets default added later if missing
        return ordered

    @staticmethod
    def _assign_unique_step_names(specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Assign unique pipeline step names. If step_name is provided, use it; if it collides, append _2, _3, ...
        If step_name is not provided, use the 'name' key. If this key occurs  multiple times, assign name_1, name_2, ...

        This method mutates specs in place and also returns it.

        Returns:
            Altered step specifications.
        """
        total_counts = Counter(s["name"] for s in specs)
        used: set[str] = set()
        per_base_index = defaultdict(int)

        for s in specs:
            explicit = s.get("step_name")
            if explicit:
                base = explicit
                candidate = base
                i = 1
                while candidate in used:
                    i += 1
                    candidate = f"{base}_{i}"
                s["step_name"] = candidate
                used.add(candidate)
                continue

            base = s["name"]
            if total_counts[base] == 1 and base not in used:
                candidate = base
            else:
                per_base_index[base] += 1
                candidate = f"{base}_{per_base_index[base]}"
                while candidate in used:
                    per_base_index[base] += 1
                    candidate = f"{base}_{per_base_index[base]}"

            s["step_name"] = candidate
            used.add(candidate)

        return specs

    @staticmethod
    def _validate_step_spec_keys(steps_spec: List[Dict[str, Any]]) -> None:
        """Validate that each step spec uses only allowed keys and includes 'name'.

        Allowed keys: {'name', 'enabled', 'params', 'step_name'}.

        Args:
            steps_spec: Raw steps specification provided by the user.

        Raises:
            ValueError: If a step is missing 'name' or contains unknown keys.
        """
        allowed = {"name", "enabled", "params", "step_name"}

        for i, spec in enumerate(steps_spec):
            if "name" not in spec:
                raise ValueError(f"Step #{i} is missing required key 'name'.")
            unknown = set(spec.keys()) - allowed
            if unknown:
                raise ValueError(
                    f"Step #{i} has unknown keys: {sorted(unknown)}. "
                    f"Allowed keys are: {sorted(allowed)}."
                )
