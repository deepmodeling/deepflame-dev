Installation
======================

Docker Containers
------------------------
For users who prefer to use Docker containers, we provide a pre-built Docker image for stable DeepFlame releases. You can pull the image from Docker Hub and run it directly without worrying about dependencies or configuring the environment.

The `pre-built image on Docker Hub <https://hub.docker.com/r/deepflamecfd/deepflame-dev>`_
includes compiled DeepFlame solvers, source code, examples, and build tools for
Linux amd64. OpenFOAM-7, Cantera 2.6, and CPU PyTorch are already installed.
For example, the ``2.0`` tag contains DeepFlame ``v2.0.0``; ``latest`` tracks the latest
validated stable release.

With Docker running, use a Linux terminal (a WSL terminal on Windows) to pull
the image and create a persistent container:

.. code-block:: bash

    docker pull deepflamecfd/deepflame-dev:2.0
    mkdir -p "$HOME/deepflame-data"
    docker run --shm-size=2g -itd \
      --name deepflame-cpu \
      --mount "type=bind,source=${HOME}/deepflame-data,target=/workspace" \
      deepflamecfd/deepflame-dev:2.0 /bin/bash
    docker exec -it deepflame-cpu bash

``--shm-size=2g`` provides 2 GB of shared memory for models such as FGM.
The mount makes files written to ``/workspace`` available in
``$HOME/deepflame-data`` on the host. Choose another host directory or container
name as needed. Run ``docker run`` once to create the container; ``-itd`` keeps
it running in the background.

Inside the container, copy the hydrogen zero-dimensional CVODE example to the
mounted directory and run it:

.. code-block:: bash

    cp -rL /opt/deepflame-dev/examples/df0DFoam/zeroD_cubicReactor/H2/cvodeIntegrator /workspace/h2
    cd /workspace/h2
    bash ./Allrun

This example uses four MPI processes. Allocate at least four CPU cores to
Docker for this run. Results are saved in ``$HOME/deepflame-data/h2`` on the
host. Use a new destination directory when copying another case.

Use ``exit`` to leave the shell. From the host, enter the running container
again with ``docker exec -it deepflame-cpu bash``. To stop and restart it:

.. code-block:: bash

    docker stop deepflame-cpu
    docker start deepflame-cpu
    docker exec -it deepflame-cpu bash

Interactive Bash shells automatically load the OpenFOAM and DeepFlame
environments through ``/root/.bashrc``:

.. code-block:: bash

    source /opt/openfoam7/etc/bashrc
    source /opt/deepflame-dev/bashrc

The container entrypoint also loads these environments for commands passed to
``docker run``. DeepFlame source, solvers, and examples are in
``/opt/deepflame-dev``. Python and Cantera are in ``/opt/deepflame``, whose
``bin`` directory is already on ``PATH``. Installed versions and the source
commit are recorded in ``/opt/deepflame-manifest``.

Building from Source
-------------------------

To install DeepFlame from source, follow the steps below.

Prerequisites
~~~~~~~~~~~~~~~~~~~~~~~~~

The default DeepFlame build uses **OpenFOAM-7**, **LibCantera**, and **PyTorch**.
The ``dfSteadyFoam`` solver also requires **PETSc** with **MUMPS** support.

First, install OpenFOAM-7.

.. Note:: For `Ubuntu 20.04 <https://releases.ubuntu.com/focal/>`_, one can install by ``apt``. For latest versions, please compile OpenFOAM-7 from source code. Check operating system version by ``lsb_release -d``.

.. code-block:: bash

    # Install OpenFOAM release by apt
    sudo sh -c "wget -O - https://dl.openfoam.org/gpg.key | apt-key add -"
    sudo add-apt-repository http://dl.openfoam.org/ubuntu
    sudo apt-get update
    sudo apt-get -y install openfoam7

OpenFOAM-7 and ParaView-5.6.0 will be installed in the ``/opt`` directory.

.. Note:: There is a commonly seen issue when installing OpenFOAM via ``apt-get install`` with an error message: ``could not find a distribution template for Ubuntu/focal``. To resolve this issue, you can refer to `issue#54 <https://github.com/deepmodeling/deepflame-dev/issues/54>`_.

Alternatively, one can `compile OpenFOAM-7 from source code <https://openfoam.org/download/source/>`_.

.. code-block:: bash

    gcc --version
    sudo apt-get install build-essential cmake git ca-certificates
    sudo apt-get install flex libfl-dev bison zlib1g-dev libboost-system-dev libboost-thread-dev libopenmpi-dev openmpi-bin gnuplot libreadline-dev libncurses-dev libxt-dev
    cd $HOME # the path OpenFOAM will be installed
    wget -O - http://dl.openfoam.org/source/7 | tar xz
    wget -O - http://dl.openfoam.org/third-party/7 | tar xz
    mv OpenFOAM-7-version-7 OpenFOAM-7
    mv ThirdParty-7-version-7 ThirdParty-7
    source OpenFOAM-7/etc/bashrc
    ./OpenFOAM-7/Allwmake -j

**LibCantera** and **PyTorch** can be easily installed via `conda <https://docs.conda.io/en/latest/miniconda.html#linux-installers>`_. If your platform is compatible, run the following command to install the dependencies.

.. code-block:: bash

    conda create -n deepflame python=3.8
    conda activate deepflame
    conda install -c cantera libcantera-devel=2.6 cantera
    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    conda install pybind11 pkg-config

.. Note:: Please go to PyTorch's official website to check your system compatability and choose the installation command line that is suitable for your platform. After installing torch, do check if torch.cuda.is_available() returns true to use GPU for DNN inference!

.. code-block:: bash

    # For CUDA-supported platforms
    conda create -n deepflame \
	pytorch torchvision torchaudio libcantera-devel easydict pybind11 pkg-config \
	-c pytorch -c nvidia -c cantera -c conda-forge
    conda activate deepflame

.. Note:: Check your ``Miniconda3/envs/deepflame`` directory and make sure the install was successful (lib/ include/ etc. exist).

Install **PETSc with MUMPS** using one of the following methods.

On `Ubuntu 20.04 <https://releases.ubuntu.com/focal/>`_, you can use APT to download
and install the prebuilt ``.deb`` packages.

.. code-block:: bash

    sudo apt install --no-install-recommends libpetsc-real3.12-dev libmumps-5.2.1

Alternatively, use ``thirdParty/install-petsc.sh`` to build
`PETSc <https://petsc.org/release/install/download/>`_ 3.12.4 from source.
The script builds `MUMPS <https://petsc.org/release/manualpages/Mat/MATSOLVERMUMPS/>`_
with MPI support and configures PETSc to use MUMPS as a parallel direct solver.
It then installs PETSc in ``thirdParty/petsc-mumps/``.

.. note::
    The script uses ``mpicc``, ``mpicxx``, and ``mpifort`` from your ``PATH``.
    Make sure they belong to the same MPI installation that OpenFOAM uses.
    If needed, source OpenFOAM's ``etc/bashrc`` first.

    To use your own source archives, place them in ``thirdParty/distfiles/``
    before running the script. Leave them compressed and keep the filenames
    specified in ``thirdParty/install-petsc.sh``, such as ``petsc-3.12.4.tar.gz``.
    The script downloads only missing archives and verifies the SHA-256
    checksum of each archive.

From the root of the cloned DeepFlame repository, run the PETSc installer
before ``configure.sh``.

.. code-block:: bash

    ./thirdParty/install-petsc.sh

Configure
~~~~~~~~~~~~~~~~~~~~~~~~~
**1. Source your OpenFOAM-7 bashrc to configure the $FOAM environment.**

.. Note:: This depends on your own path for OpenFOAM-7 bashrc.

If you have installed using ``apt-get install``, then:

.. code-block:: bash

    source /opt/openfoam7/etc/bashrc

If you compiled from source following the `official guide <https://openfoam.org/download/7-source/>`_, then:

.. code-block:: bash

    source $HOME/OpenFOAM/OpenFOAM-7/etc/bashrc

To source the bashrc file automatically when opening your terminal, type

.. code-block:: bash

    echo "source /opt/openfoam7/etc/bashrc" >> ~/.bashrc

or

.. code-block:: bash

     echo "source $HOME/OpenFOAM/OpenFOAM-7/etc/bashrc" >> ~/.bashrc

Then source the bashrc file by:

.. code-block:: bash

    source ~/.bashrc

.. Note:: Check your environment using ``echo $FOAM_ETC`` and you should get the directory path for your OpenFOAM-7 bashrc you just used in the above step.

**2. Clone the DeepFlame repository:**

.. code-block:: bash

    git clone https://github.com/deepmodeling/deepflame-dev.git

If you want to use the submodules included in DeepFlame: the `WENO scheme <https://github.com/WENO-OF/WENOEXT>`_ and the `libROUNDSchemes <https://github.com/advanCFD/libROUNDSchemes>`_, run

.. code-block:: bash

    git clone --recursive https://github.com/deepmodeling/deepflame-dev.git

Detailed instructions for compiling these two submodules can be found in their original repositories.


**3. Configure the DeepFlame environment:**

.. code-block:: bash

    cd deepflame-dev
    . configure.sh --use_pytorch
    source ./bashrc

.. Note:: Check your environment using ``echo $DF_ROOT`` and you should get the path for the ``deepflame-dev`` directory.

Build and Install
~~~~~~~~~~~~~~~~~~~~~~~~~
Finally you can build and install DeepFlame:

.. code-block:: bash

    . install.sh

.. Note:: You may see an error ``fmt`` or ``eigen`` files cannot be found. If so, go to your conda environment and install the packages as follows.
    
.. code-block:: bash

    conda install fmt 
    conda install eigen 

.. Note:: You may also come accross an error regarding shared library ``libmkl_rt.so.2`` when libcantera is installed through cantera channel. If so, go to your conda environment and check the existance of ``libmkl_rt.so.2`` and ``libmkl_rt.so.1``, and then link ``libmkl_rt.so.2`` to ``libmkl_rt.so.1``.
    
.. code-block:: bash

    cd ~/miniconda3/envs/deepflame/lib
    ln -s libmkl_rt.so.1 libmkl_rt.so.2

**If you have compiled DeepFlame successfully, you should see the print message in your terminal:**

.. figure:: compile_success.png

Other Options
~~~~~~~~~~~~~~~~~~~~~~~~~
DeepFlame also provides users with full GPU version, CVODE (no DNN version) and PaddlePaddle options. 

**1. If you just need DeepFlame's CVODE solver without DNN model, just install LibCantera via** `conda <https://docs.conda.io/en/latest/miniconda.html#linux-installers>`_.

.. code-block:: bash

    conda create -n df-notorch python=3.8
    conda activate df-notorch
    conda install -c conda-forge libcantera-devel 

If the conda env ``df-notorch`` is activated, install DeepFlame by running:

.. code-block:: bash

    cd deepflame-dev
    . configure.sh
    source ./bashrc
    . install.sh

If ``df-notorch`` not activated (or you have a self-compiled libcantera), specify the path to your libcantera:

.. code-block:: bash

    . configure.sh --libcantera_dir /your/path/to/libcantera/
    source ./bashrc
    . install.sh


**2. If you wish to employ dfMatrix and the AMGX library for accelerating PDE solving using GPU:**

.. Note:: This is still under developement.

To begin, you will need to install AMGX. You can find the instructions for installing AMGX on its official website. Follow the instructions provided to install AMGX on your system. Once you have installed AMGX, navigate to the DeepFlame directory and follow the commands below.

.. code-block:: bash

    cd deepflame-dev
    . configure.sh --amgx_dir /your/path/to/AMGX/ --libtorch_dir /path/to/libtorch/
    source ./bashrc
    . install.sh

Also, you will need to add configuration files for AMGX for each euqation under ``system`` folder and name them in the pattern of ``amgxpOptions``, ``amgxUOptions`` . Please refer to the AMGX official website to find out detailed instructions.

**If you have compiled DeepFlame with GPU solver successfully, you should see the print message in your terminal:**

.. code-block::

     = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
    |     deepflame (linked with libcantera) compiled successfully! Enjoy!!          |
    |        select the GPU solver coupled with AMGx library to solve PDE            |
     = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =


**3. If you wish to install DeepFlame with CMake**

.. Note:: This is still under developement.

You will need to follow the same procedures to install prerequisites and configure DeepFlame.

.. code-block:: bash

    cd deepflame-dev
    . configure.sh --use_pytorch
    source ./bashrc


After this, first install libraries:

.. code-block:: bash

    cd $DF_ROOT
    cmake -B build
    cd build
    make install

Now if go to ``$DF_ROOT/lib``, libraries should be ready.
Compilition of solvers are separated. Choose the solver you want to use and then go to the directory and build it. For example,


.. code-block:: bash

    cd $DF_ROOT/applications/solvers/dfLowMachFoam
    cmake -B build
    cd build
    make install

**4. If you prefer using the PaddlePaddle framework for DNN model training and inference:**

Please ensure that PaddlePaddle has been successfully installed. You can refer to the official `PaddlePaddle <https://www.paddlepaddle.org.cn/>`_ website for installation instructions.

**5. If you wish to compile DeepFlame on Arm architecture platforms:**

Please download the ``bashrc`` file and the ``linuxArm64Clang`` folder from the link `OpenFOAM7-aarch64-Clang-config-file <https://github.com/seeudong/OpenFOAM7-aarch64-Clang-config-file/archive/refs/heads/main.zip>`_ and replace the ``$OpenFOAM7/etc/bashrc`` file with the downloaded ``bashrc`` file. Then add the ``linuxArm64Clang`` folder to ``$OpenFOAM7/wmake/rules`` (``$OpenFOAM7`` is your OpenFOAM path). After that, compile OpenFOAM7 as usual and follow the steps above to compile DeepFlame.
