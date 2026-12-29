Example files for HIPPYNN 
-------------------------

The files in this directory provide examples for hippynn.
Because hippynn is for training and running machine learning models,
it requires data to run! Our example files typically contain
a header which describes where to get the data in order to run the example.
Occasionally an example file for running a model depends on running a
different example for training that model.


Suggested Starting Points
-------------------------

- If you're looking to get a basic picture of how hippynn works, see
``barebones.py``, which is about as simple of an example as can function.
If you have a basic understanding but want to see more details,
check out the jupyter notebooks ``graph_exploration.ipynb``.

- If you're looking to customize a nicely constructed training script,
 look into ``ani1x_training.py``. This trains to a large dataset
 known as ani1x, and separates out the various aspects of the 
 library as well as demonstrating how they interact together.
 It has many optional features included. 

- If you want to train charges or dipoles, see ``QM9_example.py``.  
 Prepare the data first from the raw download with ``process_QM9_data.py``.

- If you want to see how to use a model with ase or lammps,
first train a model with ``ani_aluminum_example.py``. 
Then check out ``ase_example.py`` or the ``examples/lammps/``
directory respectively.

All Examples
------------

### Training to energies and forces

| Example | Description |
|---|---|
| `barebones.py` | The shortest complete training script, for energies in QM7. |
| `QM7_example.py` | Energies in QM7, with plots, a learning rate schedule and predictions after training. |
| `ani1x_training.py` | Energies and forces in ANI-1x, with many command line options. |
| `multifidelity_ani1x_training.py` | One model for several levels of theory in ANI-1x. |
| `ani_aluminum_example.py` | Energies and forces in a periodic system (aluminum). Several other examples use this model. |
| `ani_aluminum_example_multilayer.py` | The same with two interaction layers. |
| `InPSNAPExample.py`, `TaSNAPExample.py` | Indium phosphide and tantalum datasets in the SNAP JSON format. |
| `allegro_ag_example.py` | Silver dataset, loaded using ASE. |
| `matPES_training.py` | The MatPES dataset, which covers many elements. |
| `methane_configurations.py` | Tests expressive power on 7 million methane configurations. |
| `hessian_training.py` | Energies, forces and Hessians, or Hessian-vector products. |

### Training to other properties

| Example | Description |
|---|---|
| `QM9_example.py` | Energies, charges and dipoles in QM9. |
| `cheq_ani2x_training.py` | Charge equilibration (ChEQ) model for ANI-2x. |
| `excited_states_azomethane.py` | Excited state energies, transition dipoles and non-adiabatic couplings. |
| `singlet_triplet_model.py` | Singlet and triplet energies, with a localized excitation energy. |

### Training methods

| Example | Description |
|---|---|
| `lightning_examples/barebones_lightning.py` | Training with PyTorch Lightning. |
| `lightning_examples/ani1x_lightning_by_ranks.py` | Lightning with the data divided over several GPUs. First run `split_ani1x.py`. `job_ani1x.sh` is a job script for both. |
| `hyperparameter_optimization_with_ray_and_hyperopt.py` | Hyperparameter optimization with Ray Tune and Hyperopt. |
| `hyperparameter_optimization/` | Hyperparameter optimization with Ax (`ax_opt.py`), also in parallel using Ray (`ax_opt_ray.py`). |
| `knowledge_distillation_aluminum/` | Train a small student model on the atomic energies of a teacher. First run `gen_AE.py`, then `student_aluminum.py`. |

### Using trained models

| Example | Description |
|---|---|
| `post-training_load_eval_plot.py` | Load a model, predict for a database and plot the results. |
| `feature_extraction.py` | Get the internal features of a model. |
| `ensembling_models.py` | Combine several models into an ensemble. |

### Molecular dynamics

| Example | Description |
|---|---|
| `ase_example.py`, `ase_example_multilayer.py` | Molecular dynamics of aluminum with ASE. |
| `molecular_dynamics.py` | The same system with the molecular dynamics module of hippynn. |
| `lammps/` | Export models for LAMMPS (`pickle_mliap_unified_hippynn_*.py`) and run them with the matching `in.mliap.*` input files. `hippynn_lammps_example.ipynb` runs LAMMPS from Python. |
| `coarse-graining/` | Train and run coarse-grained models, see its own `README.md`. |
| `pyseqm/` | Train the parameters of semi-empirical methods in PYSEQM (`test*.py`) and use them for molecular dynamics (`md_test.py`). |

### Preparing and inspecting data

| Example | Description |
|---|---|
| `process_QM7_data.py`, `process_QM9_data.py` | Prepare the downloaded QM7 and QM9 files for the examples above. |
| `convert_ani1x.py`, `convert_ani2x.py`, `convert_matPES.py` | Convert these datasets to the numpy format. ANI-1x can also be read directly. |
| `convert_db_to_extxyz.py` | Write a database as an EXTXYZ file. |
| `metadatabase_script.py`, `metadata_script_ani_aluminum.py` | Compute summary statistics of a dataset. |
| `close_contact_finding.py` | Find structures in which atoms are very close, and leave them out of training. |

### How hippynn works

| Example | Description |
|---|---|
| `graph_exploration.ipynb` | What the graphs behind `barebones.py` are made of. |
| `periodic_pairfinding.py` | Use a graph to find pairs in periodic systems, without a network. |
| `neighbor_speed_check.py` | Measure the speed of the neighbor search. |
