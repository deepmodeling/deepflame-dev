#!/usr/bin/env bash
# Build PETSc and parallel MUMPS with the MPI toolchain used by OpenFOAM.
set -euo pipefail
cd "$(dirname "$0")"
version=3.12.4
prefix="$PWD/petsc-mumps"
cache="$PWD/distfiles"

die() { echo "PETSc: $*" >&2; exit 1; }
[[ $# == 0 ]] || die "Usage: bash thirdParty/install-petsc.sh"
[[ $PWD != *[[:space:]]* ]] || die "Use a checkout path without spaces."
[[ ! -L $prefix ]] || die "Move the existing link $prefix aside before building from source."
[[ ${JOBS:-1} =~ ^[1-9][0-9]*$ ]] || die "JOBS must be a positive integer."
if [[ -f $prefix/lib/pkgconfig/PETSc.pc ]]; then
    echo "An installation already exists in $prefix. Move it aside to rebuild."
    exit 0
fi

fetch() {
    local url=$1 hash=$2 file="$cache/${1##*/}"
    if [[ ! -f $file ]]; then
        echo "Downloading $url"
        if command -v curl >/dev/null; then
            curl --fail --silent --show-error --location --retry 3 --output "$file.part" "$url"
        elif command -v wget >/dev/null; then
            wget -O "$file.part" "$url"
        else
            die "Install curl or wget to download $url"
        fi
        echo "$hash  $file.part" | sha256sum --check -
        mv "$file.part" "$file"
    else
        echo "$hash  $file" | sha256sum --check - || die "Replace the damaged archive $file"
    fi
}

mkdir -p "$cache"
base=https://web.cels.anl.gov/projects/petsc/download
fetch "$base/release-snapshots/petsc-$version.tar.gz" 56a941130da93bbacb3cfa74dcacea1e3cd8e36a0341f9ced09977b1457084c3
fetch https://bitbucket.org/petsc/pkg-fblaslapack/get/v3.4.2-p2.tar.gz 259717ef2cb66af6b16b9bd1624636921c31f8a40b2d88e4f5635cea63afca55
fetch https://bitbucket.org/petsc/pkg-metis/get/v5.1.0-p7.tar.gz 69cb0caf999b35773c30fce8d8f985731fa58ba85ef4dc772ffc1fd78945d710
fetch https://bitbucket.org/petsc/pkg-parmetis/get/v4.0.3-p5.tar.gz 048a3131c4ba6fb6c9201310812ffff8e65728e41bedbd9fc23440b2ca1fe60a
fetch https://bitbucket.org/petsc/pkg-scalapack/get/v2.0.2-p2.tar.gz 22c59a37fbc79be213e597f7fc59d302ae51bbf6eb2aa7ecce798d0dad719f28
fetch "$base/externalpackages/scotch-v6.0.8.tar.gz" 9457c1e7c30f073686cc217345b5a96af4166d6abbf148af84cdbab4e144b299
fetch https://bitbucket.org/petsc/pkg-mumps/get/v5.2.1-p2.tar.gz 1db92d620023b3ab318a195764f68129ab6f7cd2aea61c3d121e48c70dbc3752

export PETSC_DIR="$PWD/petsc-$version" PETSC_ARCH=arch-deepflame
if [[ ! -f $PETSC_DIR/configure ]]; then
    tar -xzf "$cache/petsc-$version.tar.gz"
fi
cd "$PETSC_DIR"
# Compatibility with CMake 4 when configuring the bundled METIS releases.
export CMAKE_POLICY_VERSION_MINIMUM=${CMAKE_POLICY_VERSION_MINIMUM:-3.5}
# Older ScaLAPACK and MUMPS sources need this flag with GFortran 10+.
fopts=-O2
if mpifort -fallow-argument-mismatch -x f95 -c /dev/null -o /dev/null >/dev/null 2>&1; then
    fopts+=" -fallow-argument-mismatch"
fi
python3 ./configure --prefix="$prefix" \
    --with-cc=mpicc --with-cxx=mpicxx --with-fc=mpifort \
    --with-fortran-bindings=0 FOPTFLAGS="$fopts" COPTFLAGS="-O2 -fcommon" \
    --with-scalar-type=real --with-precision=double --with-64-bit-indices=0 \
    --with-debugging=0 --with-shared-libraries=1 --with-x=0 \
    --with-make-np="${JOBS:-$(nproc)}" \
    --download-fblaslapack="$cache/v3.4.2-p2.tar.gz" \
    --download-scalapack="$cache/v2.0.2-p2.tar.gz" \
    --download-metis="$cache/v5.1.0-p7.tar.gz" \
    --download-parmetis="$cache/v4.0.3-p5.tar.gz" \
    --download-ptscotch="$cache/scotch-v6.0.8.tar.gz" \
    --download-mumps="$cache/v5.2.1-p2.tar.gz"
make all
make install
grep -Fxq '#define PETSC_HAVE_MUMPS 1' "$prefix/include/petscconf.h" ||
    die "MUMPS support is missing."
echo "PETSc $version with MUMPS ready in $prefix"
