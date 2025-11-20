"""
Data processing module for Facial Emotion Recognition System

This module provides tools for:
- Downloading datasets from various sources
- Loading and parsing different dataset formats
- Harmonizing emotion labels across datasets
- Merging multiple datasets
- Generating statistics and reports
- Assessing image quality
- Cleaning datasets (removing poor quality, duplicates, balancing classes)
"""

from .dataset_aggregator import DatasetAggregator, DatasetMetadata
from .dataset_downloaders import (
    DatasetDownloadManager,
    FER2013Downloader,
    CKPlusDownloader,
    AffectNetDownloader,
    RAFDBDownloader
)
from .label_harmonizer import LabelHarmonizer
from .statistics_reporter import StatisticsReporter
from .quality_assessor import ImageQualityAssessor, QualityMetrics, assess_dataset_quality
from .data_cleaner import DataCleaner, CleaningReport, clean_dataset_pipeline

__all__ = [
    'DatasetAggregator',
    'DatasetMetadata',
    'DatasetDownloadManager',
    'FER2013Downloader',
    'CKPlusDownloader',
    'AffectNetDownloader',
    'RAFDBDownloader',
    'LabelHarmonizer',
    'StatisticsReporter',
    'ImageQualityAssessor',
    'QualityMetrics',
    'assess_dataset_quality',
    'DataCleaner',
    'CleaningReport',
    'clean_dataset_pipeline'
]
