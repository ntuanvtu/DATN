"""Utility functions module - consolidated from multiple source files.

This module contains:
- Analysis utilities for event detection and criticality calculation
- Data download utilities for Zenodo datasets
- Visualization functions for plots and animations
- Deprecation helpers for maintaining backwards compatibility
"""

import functools
import inspect
import os
import re
import shutil
import warnings
import logging
from pathlib import Path
from typing import Tuple, List, Union, Optional, Mapping, Any, TYPE_CHECKING
import requests
import zipfile

import numpy as np
import pandas as pd
from matplotlib import animation
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

from energy_fault_detector2.core import Autoencoder
if TYPE_CHECKING:
    from energy_fault_detector2.fault_detector import FaultDetector

logger = logging.getLogger('energy_fault_detector')
MAX_PLOTS = 20
API_BASE = "https://zenodo.org/api"


# ==================== Analysis Functions ====================

def create_events(sensor_data: pd.DataFrame, boolean_information: pd.Series,
                  min_event_length: int = 10) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    """Create an event DataFrame based on boolean information such as predicted anomalies or a normal index
    and return a list of event DataFrames intended for further evaluation.

    Args:
        sensor_data (pd.DataFrame): A DataFrame with a timestamp as index and numerical sensor data.
        boolean_information (pd.Series): A Series with a timestamp as index and boolean values indicating events.
        min_event_length (int, optional): The smallest number of consecutive True timestamps needed to define an event.
            Defaults to 10.

    Returns:
        Tuple[pd.DataFrame, List[pd.DataFrame]]: A tuple containing:
            - event_meta_data (pd.DataFrame): A DataFrame with columns 'start', 'end', and 'duration' for each event.
            - event_data (List[pd.DataFrame]): A list of DataFrames corresponding to the sensor data during the defined events.
    """
    # Create a boolean mask for consecutive True values
    mask = (boolean_information != boolean_information.shift()).cumsum()

    # Group by the mask and filter groups where bool_series is True and has more
    # than consecutive_true_value_threshold consecutive True
    bool_mask = boolean_information.groupby(mask).transform(lambda data: data.all()).fillna(False)
    grouped_sensor_data = sensor_data[bool_mask].groupby(mask)
    event_data = [group[1] for group in grouped_sensor_data if len(group[1]) >= min_event_length]

    event_meta_data = pd.DataFrame()
    event_meta_data['start'] = [event.index[0] for event in event_data]
    event_meta_data['end'] = [event.index[-1] for event in event_data]
    try:
        event_meta_data['start'] = event_meta_data['start'].dt.round('min')
        event_meta_data['end'] = event_meta_data['end'].dt.round('min')
    except AttributeError:
        # if index is not datetimelike an attribute error is thrown. In this case do nothing
        pass
    event_meta_data['duration'] = event_meta_data['end'] - event_meta_data['start']
    return event_meta_data, event_data


def calculate_criticality(anomalies: pd.Series, normal_idx: pd.Series = None, init_criticality: int = 0,
                          max_criticality: int = 1000) -> pd.Series:
    """Calculate criticality based on anomaly detection results. Increases if an anomaly is detected during normal
    operation, eases if no anomalies are detected during normal operation. If normal_idx is not provided, it is assumed
    that all detected anomalies occur during normal operation.

    Args:
        anomalies (pd.Series): A pandas Series with boolean values indicating whether an anomaly was detected,
            indexed by timestamp.
        normal_idx (pd.Series, optional): A pandas Series with boolean values indicating normal operation, indexed by
            timestamp.
        init_criticality (int, optional): The initial criticality value. Defaults to 0.
        max_criticality (int, optional): The maximum criticality value. Defaults to 1000.

    Returns:
        pd.Series: A pandas Series representing the criticality over time, indexed by timestamp.

    Raises:
        ValueError: If the lengths of the given pandas Series for anomalies and normal_idx do not match.
    """

    if normal_idx is None:
        normal_idx = pd.Series(np.full(len(anomalies), True), index=anomalies.index)

    if len(anomalies) != len(normal_idx):
        raise ValueError('length of given pandas series anomalies and normal idx do not match!')

    anomalies = anomalies.sort_index()
    normal_idx = normal_idx.sort_index()
    criticality = [init_criticality]
    for i, anomaly in enumerate(anomalies):
        if normal_idx.iloc[i] and anomaly:
            # increase if anomaly detected during normal OP
            criticality.append(min(criticality[-1] + 1, max_criticality))
        elif normal_idx.iloc[i] and not anomaly:
            # decrease if no anomalies detected during normal OP
            criticality.append(max(criticality[-1] - 1, 0))
        else:
            criticality.append(criticality[-1])
    return pd.Series(criticality[1:], index=anomalies.index)


# ==================== Data Download Functions ====================

def parse_record_id(identifier: str) -> str:
    """Extract a Zenodo record ID from an ID, DOI, or URL.

    Accepts:
      - Numeric ID (e.g., "15846963")
      - DOI (e.g., "10.5281/zenodo.15846963")
      - Record URL (e.g., "https://zenodo.org/records/15846963")

    Args:
        identifier: Input string containing an ID, DOI, or URL.

    Returns:
        The numeric record ID as a string.

    Raises:
        ValueError: If a record ID cannot be parsed from the input.
    """
    identifier = identifier.strip()
    m = re.search(r'/records?/(\d+)', identifier)
    if m:
        return m.group(1)
    m = re.search(r'zenodo\.(\d+)$', identifier)  # DOI like 10.5281/zenodo.12345
    if m:
        return m.group(1)
    if identifier.isdigit():
        return identifier
    raise ValueError(f"Could not parse a record ID from: {identifier}")


def fetch_record(session: requests.Session, record_id: str) -> dict:
    """Fetch record metadata from Zenodo's REST API.

    Args:
        session: A requests.Session (may include auth header for restricted files).
        record_id: Numeric Zenodo record ID.

    Returns:
        Parsed JSON payload of the record.

    Raises:
        requests.HTTPError: If the HTTP request fails.
    """
    url = f"{API_BASE}/records/{record_id}"
    r = session.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def list_files(session: requests.Session, record_json: dict) -> list[dict]:
    """Return a list of file descriptors for a Zenodo record.

    Supports both embedded 'files' in the record JSON and the 'links.files'
    endpoint (newer API).

    Args:
        session: A requests.Session to use for any follow-up call.
        record_json: Record JSON as returned by fetch_record().

    Returns:
        A list of file dicts with at least 'links' and 'key'/'filename'.

    Raises:
        RuntimeError: If no files are found.
        requests.HTTPError: If loading the files listing endpoint fails.
    """
    files = []
    f = record_json.get("files")
    if isinstance(f, dict) and "entries" in f:
        files = f["entries"]
    elif isinstance(f, list):
        files = f
    else:
        files_link = record_json.get("links", {}).get("files")
        if files_link:
            r = session.get(files_link, timeout=60)
            r.raise_for_status()
            data = r.json()
            files = data.get("entries", []) or data.get("files", [])
    if not files:
        raise RuntimeError("No files found in this record.")
    return files


def download_file(session: requests.Session, url: str, dest: Path):
    """Download a single file to disk using streaming.

    Args:
        session: A requests.Session to perform the download.
        url: Direct file URL (e.g., links.content/download/self).
        dest: Destination path to write the file to.

    Raises:
        requests.HTTPError: If the download fails.
        OSError: If writing to disk fails.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with session.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def safe_extract_zip(zip_path: Path, dest_dir: Path):
    """Extract a ZIP archive safely, preventing path traversal (zip-slip).

    Validates that each member will extract under dest_dir before extraction.

    Args:
        zip_path: Path to the .zip archive.
        dest_dir: Directory to extract into (created if missing).

    Raises:
        RuntimeError: If an unsafe member path is detected.
        zipfile.BadZipFile: If the archive is invalid or corrupted.
        OSError: If filesystem operations fail.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        base = dest_dir.resolve()
        for member in zf.infolist():
            extracted = (dest_dir / member.filename).resolve()
            if base != extracted and not str(extracted).startswith(str(base) + os.sep):
                raise RuntimeError(f"Unsafe path in zip: {member.filename}")
        zf.extractall(dest_dir)


def recursive_safe_extract(zip_path: Path, dest_dir: Path, remove_archives: bool = True):
    """
    Recursively extracts ZIP files, including those found inside other ZIPs.

    Args:
        zip_path: Path to the .zip archive.
        dest_dir: Directory to extract into.
        remove_archives: Whether to delete the .zip file after successful extraction.
    """
    logger.info(f"Extracting {zip_path.name} to {dest_dir}")
    safe_extract_zip(zip_path, dest_dir)

    if remove_archives:
        try:
            zip_path.unlink()
        except OSError as e:
            logger.warning(f"Could not remove archive {zip_path}: {e}")

    # After extraction, check if any new .zip files were created in the dest_dir
    for item in list(dest_dir.rglob("*.zip")):
        recursive_safe_extract(item, item.parent, remove_archives=remove_archives)


def prepare_output_dir(out_dir: Path, overwrite: bool) -> None:
    """Ensure the output directory is ready.

    If the directory exists and overwrite is True, its contents are removed and the
    directory is recreated empty. If it exists and overwrite is False, it is left as is.
    If it does not exist, it is created.

    Args:
        out_dir: Target output directory path.
        overwrite: Whether to clear and recreate the directory if it exists.

    Raises:
        OSError: If filesystem operations fail.
        RuntimeError: If out_dir points to an unsafe path to remove.
    """
    if out_dir.exists():
        if not overwrite:
            return
        # Safety check for extremely dangerous targets
        resolved = out_dir.resolve()
        if resolved == Path("/") or str(resolved) == "":
            raise RuntimeError(f"Refusing to remove dangerous path: {resolved}")
        if out_dir.is_dir() and not out_dir.is_symlink():
            shutil.rmtree(out_dir)
        else:
            out_dir.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)


def download_zenodo_data(identifier: str = "10.5281/zenodo.15846963", dest: Path = "./downloads",
                         remove_zip: bool = True, overwrite: bool = False, flatten_file_structure: bool = True,
                         expected_file_types: Union[List[str], str] = "*.csv") -> Path:
    """ Download a Zenodo record via API and unzip any .zip files.

    Downloads all files associated with a given Zenodo record (by ID, DOI, or URL),
    saves them to a local directory, and optionally flattens nested directories
    that result from extracting ZIP archives.

    Args:
        identifier (str): Zenodo record ID, DOI (e.g., 10.5281/zenodo.15846963), or record URL.
            Defaults to the CARE2Compare dataset.
        dest (Path): Local output directory to save downloaded files. (default: downloads)
        remove_zip (bool): If True, ZIP archives will be removed after extraction.
        overwrite (bool): If True and dest already exists, contents of dest will be overwritten.
            Default is False.
        flatten_file_structure (bool): If True and unzipping results in a single top-level folder
            with no conflicting root-level files matching `expected_file_types`,
            moves its contents up one level. Default is True.
        expected_file_types (Union[List[str], str]): Glob pattern(s) used to detect existing relevant files
            at the root. If any match, flattening is skipped.
            Can be a string like '*.csv' or list like ['*.csv', '*.json']. Default is '*.csv'.

    Returns:
        Path: The absolute path to the directory containing the downloaded and unzipped data.
    """
    if isinstance(expected_file_types, str):
        expected_file_types = [expected_file_types]

    session = requests.Session()
    try:
        record_id = parse_record_id(identifier)
    except ValueError as e:
        logger.error(e)
        raise

    out_dir = Path(dest)

    try:
        if out_dir.exists() and overwrite:
            logger.info(f"Clearing output directory: {out_dir}")
        prepare_output_dir(out_dir, overwrite)
    except Exception as e:
        logger.error(f"Failed to prepare output directory: {e}")
        raise

    logger.info(f"Fetching record {record_id} metadata...")
    record = fetch_record(session, record_id)

    try:
        files = list_files(session, record)
    except RuntimeError as e:
        logger.error(e)
        raise

    downloaded = []
    for f in files:
        links = f.get("links", {})
        url = links.get("content") or links.get("download") or links.get("self")
        if not url:
            logger.error(f"Skipping file without download link: {f}")
            continue
        name = f.get("key") or f.get("filename") or Path(url.split("?", 1)[0]).name
        dest = out_dir / name
        logger.info(f"Downloading: {name}")
        download_file(session, url, dest)
        downloaded.append(dest)

    logger.info(f"Download of data from {identifier} successful.")
    # Unzip any downloaded .zip files
    for p in downloaded:
        if p.suffix.lower() == ".zip":
            extract_target = out_dir  # Extract directly into dest
            logger.info(f"Unzipping: {p.name} -> {extract_target}")
            try:
                recursive_safe_extract(p, extract_target, remove_archives=remove_zip)
            except Exception as e:
                logger.error(f"Unzipping failed for {p.name}: {e}")

    if flatten_file_structure:
        logger.info(f"Flattening file structure.")
        # Standardize structure: If unzipping created a single subfolder, move its contents up
        # This often happens with Zenodo zips.
        subdirs = [d for d in out_dir.iterdir() if d.is_dir()]
        if len(subdirs) == 1 and not any(next(out_dir.glob(pattern), None) for pattern in expected_file_types):
            redundant_dir = subdirs[0]
            logger.info(f"Flattening directory structure from {redundant_dir}")
            for item in redundant_dir.iterdir():
                shutil.move(str(item), str(out_dir / item.name))
            redundant_dir.rmdir()

    return out_dir


# ==================== Visualization Functions ====================

def plot_learning_curve(model: Union[Autoencoder, 'FaultDetector'], ax: plt.Axes = None, label: str = '',
                        **subplot_kwargs) -> Tuple[plt.Figure, plt.Axes]:
    """Plot the learning curve of the specified model.

    Args:
        model (Union[Autoencoder, 'FaultDetector']): The model for which to plot the learning curve.
        ax (Optional[plt.Axes], optional): Axes to plot the learning curve on. Defaults to None.
        label (str, optional): Label for the learning curve. Defaults to ''.
        subplot_kwargs (dict, optional): Additional keyword arguments for subplots, if no axes are passed.

    Returns:
        Tuple[plt.Figure, plt.Axes]: The figure and axes containing the plot.
    """

    if ax is None:
        fig, ax = plt.subplots(**subplot_kwargs)
    else:
        fig = ax.get_figure()

    # Check if model is a FaultDetector by checking for autoencoder attribute
    if hasattr(model, 'autoencoder'):
        model = model.autoencoder

    if model is None:
        raise ValueError('The model is not fitted.')

    if label != '':
        label = f'({label})'
    ax.plot(model.history['loss'], label=f'Train loss {label}')
    if 'val_loss' in model.history.keys():
        ax.plot(model.history['val_loss'], label=f'Validation loss {label}')
    ax.legend()
    return fig, ax


def plot_reconstruction(data: pd.DataFrame, reconstruction: pd.DataFrame, features_to_plot: Optional[List[str]] = None,
                        height_multiplier: float = 1.5, original_scale: bool = True) -> Tuple[plt.Figure, plt.Axes]:
    """Plots the original dataset and its reconstruction.

    Note: can result in a very large plot, if the dataset contains many columns/features. Use the
    `features_to_plot` parameter to specify which columns to plot.

    Args:
        data (pd.DataFrame): DataFrame containing the original data.
        reconstruction (pd.DataFrame): DataFrame containing the reconstructed data.
        features_to_plot (Optional[List[str]], optional): List of features to plot. Defaults to None (all features).
        height_multiplier (float, optional): Multiplier for the vertical size of the figure. Defaults to 1.5.
        original_scale (bool, optional): Whether to scale the y-axis using the input data. Defaults to True.
            If true, the y limits are set to minimum - std, maximum + std for each feature plotted.

    Returns:
        Tuple[plt.Figure, plt.Axes]: The figure and axes containing the plots, for further customization if needed.
    """
    to_plot = reconstruction.columns if features_to_plot is None else features_to_plot
    if any(col not in data.columns for col in to_plot):
        missing = set(to_plot) - set(data.columns)
        raise ValueError(f'The columns {missing} are not present in the dataset.')

    if len(to_plot) > MAX_PLOTS:
        warnings.warn(f"You are attempting to plot a large number of features ({len(to_plot)}). "
                      "This may result in a cluttered figure. Consider selecting fewer features to plot.")

    fig, ax = plt.subplots(len(to_plot), 1, figsize=(12, len(to_plot) * height_multiplier))

    # Plot each feature
    axes = [ax] if len(to_plot) == 1 else ax.flatten()
    for col, ax_ in zip(to_plot, axes):
        ax_.plot(data[col], label=col, alpha=0.5)
        if col in reconstruction.columns:
            ax_.plot(reconstruction[col], label='reconstruction', alpha=0.5)
        else:
            warnings.warn(f'No reconstruction available for column {col}.')
        ax_.legend(loc='upper left')
        if original_scale:
            ax_.set_ylim(data[col].min() - data[col].std(), data[col].max() + data[col].std())

    plt.tight_layout()
    return fig, ax


def plot_reconstruction_with_model(model: 'FaultDetector', data: pd.DataFrame,
                                   features_to_plot: Optional[List[str]] = None,
                                   height_multiplier: float = 1.5,
                                   original_scale: bool = True) -> Tuple[plt.Figure, plt.Axes]:
    """Plots the data and its reconstruction using the provided model. Similar to plot_reconstruction, but uses the
     'model.predict' method to get the reconstruction. Counter values are plottet as diffs or rates with their
     reconstruction.

    Args:
        model ('FaultDetector'): Fitted model with data_preprocessor and autoencoder.
        data (pd.DataFrame): Raw input data.
        features_to_plot (Optional[List[str]], optional): Columns to plot. If None, uses reconstruction columns.
        height_multiplier (float, optional): Vertical scaling for the figure. Defaults to 1.5.
        original_scale (bool, optional): If True, y-limits are based on the observed plot-series
            (min-std, max+std). Defaults to True.

    Returns:
        Tuple[plt.Figure, plt.Axes]: The figure and axes.
    """

    # Get model predictions
    predictions = model.predict(sensor_data=data)
    reconstruction = predictions.reconstruction
    # model data preprocessor
    dp = model.data_preprocessor

    # Discover counter mappings (original -> derived) from CounterDiffTransformer steps
    from energy_fault_detector2.data_preprocessing import CounterDiffTransformer
    counter_map = {}  # original counter -> derived column (e.g., energy_total_kwh -> energy_total_kwh_diff)
    for name, est in dp.named_steps.items():
        if isinstance(est, CounterDiffTransformer):
            # Need fitted attributes
            try:
                counters = getattr(est, "counters_", [])
                suffix = getattr(est, "output_suffix_", "_diff")
            except Exception:
                counters = []
                suffix = "_diff"
            for c in counters:
                counter_map[c] = f"{c}{suffix}"

    # Determine features to plot
    to_plot = list(reconstruction.columns) if features_to_plot is None else features_to_plot

    # If any counter are in features to plot, transform input data, so we can plot the diffs with their reconstructions
    if any(col in counter_map.keys() for col in to_plot):
        # replace counters with their _diff/_rate name
        to_plot = [col if col not in counter_map.keys() else counter_map[col] for col in to_plot]
        dataset_to_plot = dp.inverse_transform(dp.transform(data.copy()))[to_plot]
    else:
        dataset_to_plot = data[to_plot].copy()

    return plot_reconstruction(
        dataset_to_plot,
        reconstruction,
        features_to_plot=to_plot,
        height_multiplier=height_multiplier,
        original_scale=original_scale
    )


def plot_score_with_threshold(model: 'FaultDetector', data: pd.DataFrame, normal_index: pd.Series = None,
                              ax: plt.Axes = None, figsize: Tuple[float, float] = (8, 3),
                              show_predicted_anomaly: bool = False, show_threshold: bool = True,
                              show_criticality: bool = False, max_criticality: int = 144,
                              score_color: Optional[str] = None,
                              anomaly_color: Optional[str] = None,
                              criticality_color: Optional[str] = "C2",
                              threshold_color: Optional[str] = 'k', **subplot_kwargs
                              ) -> Tuple[plt.Figure, plt.Axes]:
    """Plots the anomaly scores of the AnomalyDetector model along with the threshold for the provided data.

    Args:
        model ('FaultDetector'): The anomaly detection model used to compute the scores.
        data (pd.DataFrame): DataFrame containing the data for which scores are computed.
        normal_index (pd.Series): Boolean series indicating whether the data points have a normal status or not.
        ax (Optional[plt.Axes], optional): Axes object to plot on. If None, a new figure and axes will be created.
        figsize (Tuple[float, float], optional): Size of the figure if a new one is created. Defaults to (8, 3).
        show_predicted_anomaly (bool, optional): Whether to show the predicted anomaly scores. Defaults to False.
        show_threshold (bool, optional): Whether to show the threshold scores. Defaults to True.
        show_criticality (bool, optional): Whether to show the criticality counter. Defaults to False.
        max_criticality (int optional): If show_criticality is True, the maximum value of the criticality counter can
            be specified. Defaults to 144 (one day of 10 min timestamps).
        score_color (Optional[str], optional): Color to use for the anomaly score.
        anomaly_color (Optional[str], optional): Color to use for the anomalous data points (using normal_index).
        criticality_color (Optional[str], optional): Color to use for the criticality counter if show_criticality is
            True. Defaults to 'C2'.
        threshold_color (Optional[str], optional): Color to use for the threshold.
        **subplot_kwargs: Additional keyword arguments for plt.subplots().

    Returns:
        Tuple[plt.Figure, plt.Axes]: The figure and axes containing the plot for further customization if needed.
    """

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize, **subplot_kwargs)
    else:
        fig = ax.get_figure()

    predictions = model.predict(data)
    scores = predictions.anomaly_score

    if normal_index is None and not show_predicted_anomaly:
        ax.scatter(scores.index, scores, s=1, alpha=0.8, c=score_color)
    elif show_predicted_anomaly:
        predicted_anomalies = predictions.predicted_anomalies
        ax.scatter(scores.index[~predicted_anomalies], scores[~predicted_anomalies], s=1, alpha=0.8, c=score_color)
        ax.scatter(scores.index[predicted_anomalies], scores[predicted_anomalies], s=1, alpha=0.8, c=anomaly_color,
                   label='predicted anomaly')
    elif normal_index is not None:
        ax.scatter(scores.loc[normal_index].index, scores.loc[normal_index], s=1, alpha=0.8, label='normal status',
                   c=score_color)
        ax.scatter(scores.loc[~normal_index].index, scores.loc[~normal_index], s=1, alpha=0.8, label='anomalous status',
                   c=anomaly_color)

    if show_threshold:
        if isinstance(model.threshold_selector.threshold, float):
            ax.axhline(model.threshold_selector.threshold, linestyle='--', label='threshold', c=threshold_color)
        else:
            threshold = model.threshold_selector.threshold
            if isinstance(scores, pd.Series):
                threshold = pd.Series(model.threshold_selector.threshold, index=scores.index)
            ax.plot(threshold, linestyle='-', linewidth=.7, label='threshold', c=threshold_color)

    if show_criticality:
        crit = predictions.criticality(normal_idx=normal_index, max_criticality=max_criticality)
        ax2 = ax.twinx()
        ax2.plot(crit, label='criticality counter', color=criticality_color)
        ax2.legend(loc='upper right', markerscale=3)
        ax2.set_ylabel('criticality')

    ax.set_ylabel('anomaly score')

    # Get handles and labels from the current axes
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        # Only create the legend if there are labels found
        legend = ax.legend(loc='upper left', markerscale=3)
        for h in legend.legend_handles:
            h.set_alpha(1)

    return fig, ax


def plot_arcana_mean_importances(importances: pd.Series, top_n_features: int = 10, figsize: Tuple = (8, 8),
                                 ax: plt.Axes = None, **subplot_kwargs) -> Tuple[plt.Figure, plt.Axes]:
    """Plot the RCA importances as a horizontal bar plot.

    Args:
        importances (pd.Series): Series containing the RCA importances of the features.
        top_n_features (int, optional): Number of features to plot. Defaults to 10.
        figsize (Tuple[float, float], optional): Size of the figure if a new one is created. Defaults to (8, 8).
        ax (Optional[plt.Axes], optional): Axes object to plot on. If None, a new figure and axes will be created.
        **subplot_kwargs: Additional keyword arguments for plt.subplots().

    Returns:
        Tuple[plt.Figure, plt.Axes]: The figure and axes containing the plot for further customization if needed.
    """

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize, **subplot_kwargs)
    else:
        fig = ax.get_figure()
    to_plot = importances.sort_values(ascending=True)[-top_n_features:]
    ax.barh(y=to_plot.index,
            width=to_plot.values, align='center')
    ax.set_yticks(range(len(to_plot)))
    ax.set_yticklabels(to_plot.index, rotation=45)
    ax.tick_params(axis='both', which='major', labelsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel('RCA importance')
    return fig, ax


def plot_arcana_losses(losses: pd.DataFrame, figsize: Tuple = (8, 8)) -> None:
    """Plots the graphs for the ARCANA losses: Loss 1, Loss 2, and Combined Loss.

    Args:
        losses (pd.DataFrame): A DataFrame with iteration numbers as index and the columns representing the losses.
        figsize (Tuple[float, float], optional): Size of the figure if a new one is created. Defaults to (8, 8).
    """
    # Create subplots for each loss type
    fig, axs = plt.subplots(3, 1, figsize=figsize, sharex=True)  # 3 rows, 1 column
    fig.suptitle('RCA Losses')

    # Loop through each Arcana version and plot each loss type
    for i, loss_name in enumerate(losses.columns):
        loss_values = losses[loss_name]
        iterations = list(losses.index)

        # Plot each loss type in the corresponding subplot
        axs[i].plot(iterations, loss_values, label=loss_name, linestyle='-', linewidth=2)
        axs[i].set_ylabel(loss_name)
        axs[i].set_xlabel('iterations')


def animate_bias(bias_list: List[pd.DataFrame], selected_column_names: List[str], filename: str = 'arcana_bias.gif',
                 figsize: Tuple = (8, 8)):
    """Plots biases as a bar plot and animates it over the iterations.

    Args:
        bias_list (List[pd.DataFrame]): A list of pandas DataFrames containing ARCANA biases recorded over the
            iterations.
        selected_column_names (List[str]): Names of the features which should be plotted.
        filename (str, optional): Name of the GIF file. Defaults to 'arcana_bias.gif'.
        figsize (Tuple[float, float], optional): Size of the figure if a new one is created. Defaults to (8, 8).
    """
    df_list = [x[selected_column_names] for x in bias_list]
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(selected_column_names, np.abs(df_list[0]))
    ax.tick_params("x", rotation=45)

    def update_frame(frame):
        plt.title(f'Iteration {frame * 50}')
        for bar, height in zip(bars, np.abs(df_list[frame])):
            bar.set_height(height)
        return bars

    ax.set_ylim(0, np.max([np.max(np.abs(arr)) for arr in df_list]) + 1)
    ani = animation.FuncAnimation(fig, update_frame, interval=200,  frames=len(df_list), repeat=False)
    ani.save(filename, writer='pillow')


def animate_corrected_input(corrected_list: List[pd.DataFrame], selected_column_names: List[str],
                            initial_input: pd.DataFrame, expected_result: pd.DataFrame = None,
                            filename: str = 'arcana_corrected_input.gif', figsize: Tuple = (8, 8)):
    """Plots graphs of ARCANA corrected inputs, which are the initial_input + bias, and animates them.

    Args:
        corrected_list (List[pd.DataFrame]): A list of pandas DataFrames containing ARCANA corrected inputs recorded
            over the iterations.
        selected_column_names (List[str]): Names of the features which should be plotted.
        initial_input (pd.DataFrame): Input at the starting point of the ARCANA optimization.
        expected_result (Optional[pd.DataFrame], optional): Expected normal behavior for debugging and verifying
            results. Defaults to None.
        filename (str, optional): Name of the GIF file. Defaults to 'arcana_corrected_input.gif'.
        figsize (Tuple[float, float], optional): Size of the figure if a new one is created. Defaults to (8, 8).
    """
    fig, axs = plt.subplots(nrows=len(selected_column_names), figsize=figsize, sharex=True)
    df_list = [x[selected_column_names] for x in corrected_list]
    selected_initial_input = initial_input[selected_column_names]
    new_column_names = {}
    for name in selected_column_names:
        new_column_names[name] = 'original ' + name

    # determine y_max values for each subplot
    addon_list = [selected_initial_input]
    if expected_result is not None:
        selected_expected_result = expected_result[selected_column_names]
        addon_list.append(selected_expected_result)
        selected_expected_result = selected_expected_result.rename(columns=new_column_names)

    for i, column in enumerate(selected_column_names):
        y_max = np.max([np.max(df[column]) for df in df_list + addon_list])
        axs[i].set_ylim(0, y_max + 0.25)
        axs[i].tick_params("x", rotation=45)

    # Animation function
    def update_frame(frame):
        """Plots the initial input and the corrected input from the ARCANA iteration number determined by the current frame.
        Optionally, expected results can also be plotted if they are provided. """
        for ax in axs:
            ax.clear()
        for i, column in enumerate(selected_column_names):
            axs[i].plot(selected_initial_input[column], alpha=0.5)
            if expected_result is not None:
                axs[i].plot(selected_expected_result[column], alpha=0.5)
            df = df_list[frame]
            axs[i].plot(df[column])
            if len(column) > 15:
                axs[i].set_ylabel(column[:15] + "...",)
            else:
                axs[i].set_ylabel(column)
            axs[i].set_ylim(0, y_max + 0.25)
            fig.suptitle(f'Iteration {frame * 50}')
        return axs

    ani = animation.FuncAnimation(fig, update_frame, interval=200, frames=len(df_list), repeat=False)
    ani.save(filename, writer='pillow')


def plot_arcana_importance_series(importances: List[pd.DataFrame], num_features: Optional[int] = 5,
                                  anomaly_events: Optional[pd.DataFrame] = None,
                                  ax: Optional[plt.Axes] = None, figsize: Optional[Tuple[float, float]] = (8, 3),
                                  **subplot_kwargs):
    """Plots the importance time series for the features with the highest average importance across all timestamps.

    Args:
        importances (List[pd.DataFrame]): Contains pandas DataFrames with importance values for different features
            (columns) across a range of timestamps (index).
        num_features (Optional[int]): Number of features to plot for each event. The features with the highest maximum
            importance across all analyzed event timestamps are selected. Defaults to 5.
        anomaly_events (Optional[pd.DataFrame]): DataFrame with columns 'start', 'end', and 'duration' describing
            detected anomaly events. Defaults to None.
        figsize (Tuple[float, float], optional): Size of the figure if a new one is created. Defaults to (8, 8).
        ax (Optional[plt.Axes], optional): Axes object to plot on. If None, a new figure and axes will be created.
        **subplot_kwargs: Additional keyword arguments for plt.subplots().

    Returns:
        None
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize, **subplot_kwargs)
    else:
        fig = ax.get_figure()

    top_feature_list = []
    for importance in importances:
        top_feature_list += list(importance.columns[importance.mean(axis=0).argsort()[-num_features:].values])
    top_features = set(top_feature_list)

    all_lines = []
    for i, feature in enumerate(top_features):
        feature_lines = tuple()
        for importance in importances:
            line = ax.plot(importance[feature], color=f'C{i}', marker='o')
            feature_lines += tuple(line)
        all_lines.append(feature_lines)
    ax.legend(handles=all_lines, labels=top_features, handler_map={tuple: HandlerTuple(ndivide=None)})
    ax.set_yscale('log')
    if anomaly_events is not None:
        for i in range(len(anomaly_events)):
            ax.axvspan(anomaly_events.iloc[i]['start'], anomaly_events.iloc[i]['end'], alpha=0.1, color='red')


# ==================== Deprecation Functions ====================

def deprecate_kwargs(mapping: Mapping[str, str], *, prefer: str = "old"):
    """Decorator to deprecate parameter names. Works for functions and methods (keeps 'self' in bound arguments).

    Args:
        mapping: {old_name: new_name}
        prefer: "old" or "new" to resolve conflicts when both provided.
    """

    if prefer not in {"old", "new"}:
        raise ValueError("prefer must be 'old' or 'new'")

    def decorator(func):
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = sig.bind_partial(*args, **kwargs)
            provided = dict(bound.arguments)  # includes 'self' for methods if passed

            # start from what was provided; we'll call the function with these resolved arguments
            call_kwargs = dict(provided)

            for old, new in mapping.items():
                if old not in provided:
                    continue

                old_val = provided[old]
                new_passed = new in provided
                new_val = provided.get(new)

                # usage warning
                warnings.warn(f"'{old}' is deprecated; use '{new}' instead",
                              DeprecationWarning, stacklevel=3)

                if not new_passed:
                    call_kwargs[new] = old_val
                    call_kwargs.pop(old, None)
                else:
                    if old_val != new_val:
                        if prefer == "old":
                            warnings.warn(
                                f"Both '{old}' (deprecated) and '{new}' were provided with different values; "
                                f"the deprecated '{old}' value will be used.",
                                DeprecationWarning, stacklevel=3,
                            )
                            call_kwargs[new] = old_val
                            call_kwargs.pop(old, None)
                        else:
                            warnings.warn(
                                f"Both '{old}' (deprecated) and '{new}' were provided with different values; "
                                f"the explicit '{new}' value will be used and '{old}' ignored.",
                                DeprecationWarning, stacklevel=3,
                            )
                            call_kwargs.pop(old, None)
                    else:
                        # identical: prefer new name, drop old
                        call_kwargs.pop(old, None)
                        call_kwargs[new] = new_val

            # Call original with resolved bound arguments (positional converted to keywords)
            return func(**call_kwargs)

        return wrapper

    return decorator
