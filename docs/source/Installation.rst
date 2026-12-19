
Installation
============

We recommend installing GenOT in its own conda environment with Python 3.9.

Get the code and create the environment:

.. code-block:: bash

   git clone https://github.com/wrab12/GenOT
   cd GenOT

   conda create -n GenOT python=3.9
   conda activate GenOT

Install R with mclust, then somoclu. ``rpy2`` needs R when it is built, so this step comes before ``pip install``:

.. code-block:: bash

   conda install -c conda-forge r-base r-mclust
   conda install -c conda-forge somoclu

Install GenOT and its Python dependencies:

.. code-block:: bash

   pip install -e .

Install PyTorch and PyTorch Geometric for your CUDA version (see the `PyTorch <https://pytorch.org/get-started/locally/>`_ and `PyG <https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html>`_ installation guides). For CUDA 12.1:

.. code-block:: bash

   pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
       --index-url https://download.pytorch.org/whl/cu121
   pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
       -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
   pip install torch_geometric

Check the installation with the smoke test, which runs in about a minute and ends with ``[smoke] ALL PASS``:

.. code-block:: bash

   python smoke_test.py

To run the tutorials, download the datasets from `Google Drive <https://drive.google.com/drive/folders/1Id4p7bpOruKgPL-sy2iT72D13P2H_w9P?usp=drive_link>`_ into the ``Data`` folder of the repository.
