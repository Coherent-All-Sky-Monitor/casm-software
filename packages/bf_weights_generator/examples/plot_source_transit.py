#!/usr/bin/env python
"""DEPRECATED shim (2026-08-20). This example predated the packaged tool and
drew every beam as one fixed-FWHM ellipse, which shows misleading gaps
(operator complaint). Use the package:

    casm-bf-source-transit <weights.h5> --sources sun ...

which draws per-beam half-power extents from the exact array factor and
prints the exact transit table. This shim just forwards there.
"""
import sys
from bf_weights_generator.plot_transit import main

if __name__ == "__main__":
    sys.exit(main())
