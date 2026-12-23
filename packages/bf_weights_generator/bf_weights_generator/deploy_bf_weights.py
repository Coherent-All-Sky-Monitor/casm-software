"""Former home of the weights upload tool.

Uploads, restart defaults and the registry moved to casm-services: run
`casm-deploy-weights` from casm_t2. The DADA helpers live in
`bf_weights_generator.weights_dada`; they are re-exported here so old imports
keep working.
"""

import sys

from bf_weights_generator.weights_dada import (  # noqa: F401
    FORMAT_CB,
    FORMAT_IB,
    HDR_SIZE,
    LOCAL_BASENAME,
    N_CB_ANTS,
    N_SIG_SLOTS,
    N_SUBBANDS,
    SUBBAND_WIDTH,
    UTC_FMT,
    build_header,
    load_ib_weights,
    local_staged_name,
    write_dada_file,
)

MOVED = ("deploy_bf_weights moved to casm-services. Run `casm-deploy-weights --help` "
         "(package casm_t2) to upload weights or save restart defaults.")


def main(argv=None):
    sys.exit(MOVED)


if __name__ == "__main__":
    main()
