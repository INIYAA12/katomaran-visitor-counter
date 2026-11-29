
"""Model loading and optimized CPU thread settings."""

import os
import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    n = num_threads if num_threads > 0 else min(4, os.cpu_count() or 1)
    cv2.setNumThreads(1)
    return n


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Reduce idle CPU consumption and thread contention.
    
    return ort.InferenceSession(
        str(path),
        sess_options=so,
        providers=["CPUExecutionProvider"]
    )


def load_models(cfg):
    n = set_threads(cfg["num_threads"])

    detector = Detector(
        cfg["models"]["detector"],
        cfg["det_input_size"],
        cfg["det_conf"],
        session=_session(cfg["models"]["detector"], n)
    )

    embedder = Embedder(
        _session(cfg["models"]["recognizer"], n)
    )

    return detector, embedder
