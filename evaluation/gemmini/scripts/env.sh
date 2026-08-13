# Shared environment for the baseline (simulator) image.
# chipyard, gemmini and the RISC-V toolchain are built into the image at fixed paths.
# Sourced by the simulator-facing scripts here.

CHIPYARD=/gemmini/chipyard
GEMMINI=$CHIPYARD/generators/gemmini
HARNESS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# The C kernels to cross-compile. Defaults to the copy baked into the image; the host
# wrapper points this at the bind-mounted repo so kernel edits need no image rebuild.
GEMMINI_TESTS_DIR=${GEMMINI_TESTS_DIR:-$HARNESS/tests}

# chipyard's generated env.sh assumes an interactive shell that has already run
# `conda init`; bootstrapping conda.sh explicitly makes it work under `docker exec`.
# The conda activation hooks expand unset variables ("eval oldval=\$$thing"), so
# nounset has to be lifted across them and restored for the calling script.
if [[ $- == *u* ]]; then _act_restore_u=1; else _act_restore_u=0; fi
set +u
source "$CHIPYARD/.conda-env/etc/profile.d/conda.sh"
conda activate "$CHIPYARD/.conda-env"
source "$CHIPYARD/scripts/fix-open-files.sh"
if [ "$_act_restore_u" = 1 ]; then set -u; fi
unset _act_restore_u

export CHIPYARD GEMMINI HARNESS GEMMINI_TESTS_DIR
