"""Declare Milo as a package."""
import logging
import sys

__version__ = "1.2.0"

log = logging.getLogger()
stdout = logging.StreamHandler(sys.stdout)
stdout.setLevel(logging.DEBUG)
log.addHandler(stdout)
