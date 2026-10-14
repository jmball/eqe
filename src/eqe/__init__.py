try:
    from importlib.metadata import version, PackageNotFoundError
except ImportError:  # Python 3.6 and 3.7
    from importlib_metadata import version, PackageNotFoundError

# get version if package has been installed
try:
    __version__ = version(__name__)
except PackageNotFoundError:
    __version__ = '0.0.0'

from .eqe import *
