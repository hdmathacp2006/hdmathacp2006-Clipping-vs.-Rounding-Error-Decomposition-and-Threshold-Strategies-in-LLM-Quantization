"""Experiment orchestration, statistical UQ, A3 ablation suites, and reporting."""
from __future__ import annotations

from src.experiments.a3_suite import A3ExperimentSuite, ClipWeightedHistogramMse, reversal_study, run_a3
from src.experiments.reporting import ResultReporter, archived_formats, group_asym_results, matrix_results, write_figures
from src.experiments.runner import EvaluationStage, ExperimentRunner, SnapshotStore, WeightSweeper, run_directory
from src.experiments.stats import BootstrapInterval, BootstrapUQ, ComplexityBenchmark, log_log_slope, paired_document_bootstrap, run_cpu_studies, token_iid_bootstrap

__all__ = [
    "A3ExperimentSuite",
    "BootstrapInterval",
    "BootstrapUQ",
    "ClipWeightedHistogramMse",
    "ComplexityBenchmark",
    "EvaluationStage",
    "ExperimentRunner",
    "ResultReporter",
    "SnapshotStore",
    "WeightSweeper",
    "archived_formats",
    "group_asym_results",
    "log_log_slope",
    "matrix_results",
    "paired_document_bootstrap",
    "reversal_study",
    "run_a3",
    "run_cpu_studies",
    "run_directory",
    "token_iid_bootstrap",
    "write_figures",
]
