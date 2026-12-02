"""Solver-neutral system-tier surface preparation contracts.

``config.SurfacePreparation`` validates explicit source precedence, missing-value
policies and watershed treatment. ``locator.SurfaceProducts.for_system`` declares
all shared product paths and derives their prepared grid. ``record.SurfaceRecord``
validates and atomically publishes ordered preparation provenance. These modules
perform no preparation at import time; raster libraries are loaded by grid lookup
only. System configuration and consumers are wired by the surface-runner cutover.
"""
