Installation
============

GenOT runs on Python 3.9 to 3.12. We recommend installing it in its own conda environment:

.. code-block:: bash

   conda create -n GenOT python=3.11
   conda activate GenOT
   pip install git+https://github.com/wrab12/GenOT.git

This also installs PyTorch. For a specific CUDA version, install ``torch`` first with the command from the `PyTorch installation guide <https://pytorch.org/get-started/locally/>`_.

Optional packages
-----------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Packages
   * - ``clustering(method='mclust')``, the method used in the paper
     - ``conda install -c conda-forge r-base r-mclust``, then ``pip install "rpy2>=3.5,<3.6"``
   * - ``find_hvg_somde``
     - ``conda install -c conda-forge somoclu``
   * - ``PASTE2_align_spatial_data``
     - ``pip install paste2``
   * - ``plot_gene_flow``
     - ``pip install plotly``

Running the tutorials
---------------------

Install everything from a clone of the repository. ``rpy2`` needs R when it is built, so R comes first:

.. code-block:: bash

   git clone https://github.com/wrab12/GenOT
   cd GenOT
   conda install -c conda-forge r-base r-mclust somoclu
   pip install -e ".[all]"

Check the installation with the smoke test, which ends with ``[smoke] ALL PASS``:

.. code-block:: bash

   python smoke_test.py

Then download the datasets from `Google Drive <https://drive.google.com/drive/folders/1Id4p7bpOruKgPL-sy2iT72D13P2H_w9P?usp=drive_link>`_ into the ``Data`` folder of the repository.
