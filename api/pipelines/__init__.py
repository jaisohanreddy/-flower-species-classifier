"""The pipeline registry.

Three independent pipelines, keyed by id. Building the registry constructs the
pipeline objects but touches no model file; `prepare_all()` is what verifies,
loads and warms them.
"""
from api import config
from api.errors import PipelineUnavailable
from api.pipelines.augmented_cnn import AugmentedCnnPipeline
from api.pipelines.base import Pipeline
from api.pipelines.specialist6 import Specialist6Pipeline
from api.pipelines.stage3_mobilenet import Stage3MobileNetPipeline

PIPELINE_CLASSES = {
    config.SPECIALIST6: Specialist6Pipeline,
    config.STAGE3_MOBILENET: Stage3MobileNetPipeline,
    config.AUGMENTED_CNN: AugmentedCnnPipeline,
}


class Registry:
    """Holds the pipelines and their verification/load/warm-up state."""

    def __init__(self, pipelines):
        self._pipelines = {pipeline.id: pipeline for pipeline in pipelines}
        missing = [pid for pid in self._pipelines if pid not in config.PIPELINE_IDS]
        if missing:
            raise ValueError(f"unknown pipeline ids: {missing}")

    def __contains__(self, pipeline_id):
        return pipeline_id in self._pipelines

    def ids(self):
        return [pid for pid in config.PIPELINE_ORDER if pid in self._pipelines]

    def get(self, pipeline_id):
        """Return a pipeline, or raise PipelineUnavailable if it cannot serve."""
        pipeline = self._pipelines[pipeline_id]
        pipeline.require_available()
        return pipeline

    def peek(self, pipeline_id):
        """Return a pipeline without checking availability (metadata only)."""
        return self._pipelines[pipeline_id]

    def descriptors(self):
        """Static metadata for /api/models. Loads nothing and runs no inference."""
        return [self._pipelines[pid].descriptor() for pid in self.ids()]

    def health(self):
        return {pid: self._pipelines[pid].state.as_dict() for pid in self.ids()}

    def prepare_all(self):
        """verify -> load -> warm up each pipeline. Returns {id: available}.

        A pipeline that fails is recorded and left unavailable; the others
        still serve. The caller decides whether an unavailable default is
        fatal.
        """
        return {pid: self._pipelines[pid].prepare() for pid in self.ids()}


def build_registry():
    """Construct all three pipelines. No model file is opened here."""
    return Registry([cls() for cls in PIPELINE_CLASSES.values()])


__all__ = [
    "AugmentedCnnPipeline",
    "Pipeline",
    "PipelineUnavailable",
    "Registry",
    "Specialist6Pipeline",
    "Stage3MobileNetPipeline",
    "build_registry",
]
