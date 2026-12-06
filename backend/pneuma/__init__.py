"""
ALVEOVIA - an AI-powered Digital Lung Twin.

A software-only platform that models where inhaled pollution actually lands
inside a specific person's respiratory tract, how long it stays there, and what
that means for their lung function - then optimises their day to reduce it.

Package layout
--------------
``pneuma.physiology``  aerosol mechanics, ICRP-66 dosimetry, ventilation
``pneuma.twin``        the state engine: compartment ODEs and derived indices
``pneuma.data``        key-less ingestion from Open-Meteo, OSM, OSRM
``pneuma.fusion``      regional-to-street-level downscaling
``pneuma.simulation``  routines, timelines and the exposure walk
``pneuma.ml``          learned models: kriging GNN, forecaster, fingerprinting
``pneuma.xai``         attribution and counterfactual explanation
``pneuma.optimize``    behavioural optimisation against the burden objective
``pneuma.api``         FastAPI surface
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
