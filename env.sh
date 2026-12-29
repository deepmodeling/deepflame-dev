# Source this file from Bash after loading OpenFOAM 7, Cantera and PETSc.
if [[ -z ${WM_PROJECT_DIR:-} || -z ${WM_OPTIONS:-} || ${WM_PROJECT_VERSION:-} != 7 ]]; then
    echo 'Source the OpenFOAM Foundation 7 etc/bashrc first.' >&2
    return 1
fi
export DF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export DF_SRC="$DF_ROOT/src"
export SRC_ORIG="$DF_ROOT/platforms/$WM_OPTIONS/openfoam-src"
export DF_LIBBIN="$DF_ROOT/platforms/$WM_OPTIONS/lib"
export DF_APPBIN="$DF_ROOT/platforms/$WM_OPTIONS/bin"
export CANTERA_ROOT="${CANTERA_ROOT:-${CONDA_PREFIX:-}}"
if [[ -z $CANTERA_ROOT || ! -d "$CANTERA_ROOT/include/cantera" ]]; then
    echo 'Set CANTERA_ROOT to the Cantera 2.6 install prefix.' >&2
    return 1
fi
export DF_CANTERA_LIB="$CANTERA_ROOT/lib/libcantera.so"
if [[ ! -f "$DF_CANTERA_LIB" ]]; then
    export DF_CANTERA_LIB="$CANTERA_ROOT/lib/libcantera_shared.so"
fi
if [[ ! -f "$DF_CANTERA_LIB" ]]; then
    echo "Missing shared Cantera library under $CANTERA_ROOT/lib" >&2
    return 1
fi
export CANTERA_DATA="$CANTERA_ROOT/share/cantera/data"
export CANTERA_MECH=1 CANTERA_REACTION=1 CANTERA_THERMO=1 CANTERA_TRANSPORT=1
unset LIBTORCH_ROOT PYTHON_INC_DIR PYTHON_LIB_DIR AMGX_DIR ODE_GPU_SOLVER
export PATH="$DF_APPBIN:$PATH"
if [[ -n ${PETSC_DIR:-} ]]; then
    _petsc_lib="$PETSC_DIR${PETSC_ARCH:+/$PETSC_ARCH}/lib"
    export PKG_CONFIG_PATH="$_petsc_lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    export LD_LIBRARY_PATH="$_petsc_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset _petsc_lib
fi
export LD_LIBRARY_PATH="$DF_LIBBIN:$CANTERA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
