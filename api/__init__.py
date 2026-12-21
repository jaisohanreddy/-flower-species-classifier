"""Local inference API for the Flower Species Classifier website.

Three independent pipelines share one HTTP endpoint and exactly one piece of
code: predict.prepare_image. Nothing in this package modifies the research
code, the trained checkpoints or the frozen calibration files.
"""
