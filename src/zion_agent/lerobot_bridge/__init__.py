"""Runs LeRobot in its own Python environment and talks to it over a local connection.

LeRobot pins versions of transformers and other packages that this application cannot use, so it is
never imported here. ``worker/`` runs inside LeRobot's environment; :mod:`.client` runs here.
"""
