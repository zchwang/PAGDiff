# PAGDiff

PAGDiff is a pocket-aware small-molecule generation model based on graph diffusion. During training, PAGDiff incorporates a pre-trained molecular geometry prior model, MolGeo, to constrain and guide bond lengths, bond angles, and dihedral angles of the generated molecules. This enables the generation process to follow chemically reasonable geometric distributions while conditioning on the structural information of the binding pocket. As a result, PAGDiff not only generates molecules with desired properties but also significantly improves the structural stability and chemical validity of the generated molecules. 

<img src="models/PAGDiff.png">

## Conda environment
The environment of PAGDiff can be created using conda, and the main packages are as follows:

        torch==2.6.0+cu126
        torch-scatter==2.1.2+pt26cu126
        torch-geometric==2.7.0
        numpy==2.2.6
        pandas==2.3.3
        rdkit==2025.9.3

Besides, we also need to install Autodock Vina for efficient binding stength evaluation.

        pip install meeko==0.1.dev3 pdb2pqr vina==1.2.2
        python -m pip install git+https://github.com/Valdes-Tresanco-MS/AutoDockTools_py3

## Usage
### 1. Preprocessing of PDBbind2020
PAGDiff is trained on the PDBbind2020 dataset, which requires preprocessing before training and evaluation. The datasets before and after preprocessing can be downloaded here. `raw_PDBbind2020` and `processed_PDBbind2020` correspond to the unprocessed and preprocessed datasets, respectively, and should be placed under `datasets`. You may directly use `processed_PDBbind2020`. Alternatively, if you wish to preprocess the dataset from scratch, please execute the following command:

        python process_dataset.py

After that, you will get `processed_PDBbind2020`.  Then, run the following command to extract the input features for PAGDiff:

        python generate_pagdiff_features.py

This will generate the file `PDBbind2020_pagdiff_features.npy`.

### 2. Training PAGDiff
Before training PAGDiff, in addition to preparing the feature file, you need to download the MolGeo pretrained checkpoint `molgeo_model.pth` from [Zenodo](https://zenodo.org/records/19054945) and place it under the `ckpts` directory. Then, run the following command to start training:

        python scripts/train.py \
                -data_fpath datasets/pagdiff_dataset/PDBbind2020_pagdiff_features.npy \
                -split_fpath datasets/pagdiff_dataset/data_split.npy \
                -config_fpath scripts/config.yml \
                -molgeo_fpath ckpts/molgeo_model.pth \
                -molgeo_weight 0.001 \  # [0.001, 0.005, 0.01]
                -out_dpath out_pagdiff

### 3. Sampling
Before using PAGDiff, please ensure that the pretrained models have been downloaded from Zenodo and placed in the ckpts directory. If you would like to perform sampling for the targets in the test set, please run the following command:

        python scripts/sampling.py \
                -data_dpath datasets/pagdiff_dataset/processed_PDBbind2020 \
                -split_fpath datasets/pagdiff_dataset/data_split.npy \
                -config_fpath scripts/config.yml \
                -model_fpath ckpts/pagdiff_0.001-molgeo.pth \
                -num_mols 100 \
                -batch_size 50 \
                -device cuda:0 \
                -out_dpath outputs

To generate small molecules from scratch for a given target, run the following command:

        python scripts/custom_sampling.py \
                -prot_fpath datasets/pagdiff_dataset/processed_PDBbind2020/6uyy/6uyy_protein_noHETATM.pdb \
                -ref_lig_fpath datasets/pagdiff_dataset/processed_PDBbind2020/6uyy/6uyy_ligand.pdb \
                -basename 6uyy \
                -config_fpath scripts/config.yml \
                -model_fpath ckpts/pagdiff_0.001-molgeo.pth \
                -num_mols 100 \
                -batch_size 50 \
                -device cuda:0 \
                -out_dpath custom_outputs