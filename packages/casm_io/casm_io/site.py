"""Site values (data directories, hosts) are read from outside the code.

The first of these that is set wins:
  1. the override argument, usually a command-line option;
  2. the environment variable CASM_<NAME>, for example CASM_VIS_DIR;
  3. the site file, $CASM_SITE_CONFIG or ~/.config/casm/site.toml.

There are no built-in site defaults: a missing value is an error that says
how to set it.
"""

import os
import tomllib
from functools import cache
from pathlib import Path


class SiteValueMissing(LookupError):
    pass


def site_file():
    return Path(os.environ.get("CASM_SITE_CONFIG", Path.home() / ".config" / "casm" / "site.toml"))


@cache
def _read(path):
    if not path.exists():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def site_value(name, override=None):
    """The site value `name` (a key of site.toml), or `override` when given."""
    if override is not None:
        return override
    from_env = os.environ.get(f"CASM_{name.upper()}")
    if from_env:
        return from_env
    path = site_file()
    values = _read(path)
    if name in values:
        return values[name]
    raise SiteValueMissing(
        f"site value '{name}' is not set. Pass it as an option, set CASM_{name.upper()}, "
        f"or add '{name} = ...' to {path}.")


def site_path(name, override=None):
    """Like site_value, as a Path with ~ expanded."""
    return Path(site_value(name, override)).expanduser()
