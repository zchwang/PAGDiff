import numpy as np
import pandas as pd
import os, sys
import yaml
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch as th
import re
from rdkit import Chem
from rdkit.Chem import AllChem
from models.diff_utils import make_data_placeholder
from features.featurizer import Protein, ProteinPocket
from tqdm import tqdm
from models.model import PocketAwareDiffusion
from models.molgeo_model import LigandGeometricMDN
from easydict import EasyDict
from utils.sample_utils import *
from utils.evaluation.docking_vina import VinaDockingTask
from argparse import RawDescriptionHelpFormatter
import argparse

def generate_mols(prot_fpath, props, model, pock_nfeats, pock_pos, num_mols, shared_pool, batch_size, device):
    # sample the atom number 
    pocket_size = get_pocket_size(pock_pos.numpy())
    atom_number_list = [sample_atom_num(pocket_size) for _ in range(num_mols)]
    
    atom_number_batch = make_batch(atom_number_list, interval=batch_size)
    all_output_predictions = []
    for i, atom_num_list in tqdm(enumerate(atom_number_batch), desc="Sample"):
        n_mols = len(atom_num_list)
        batch_node, halfedge_index, batch_halfedge = make_data_placeholder(atom_num_list, device)
        pock_n_batch, batch_pock_nfeats, batch_pock_pos = make_pocket_batch(pock_nfeats, pock_pos, n_mols, device)
        preds = model.sample(
            n_graphs=n_mols,
            pock_batch=pock_n_batch,
            pock_node=batch_pock_nfeats,
            pock_pos=batch_pock_pos,
            lig_batch=batch_node,
            halfedge_index=halfedge_index,
            halfedge_batch=batch_halfedge,
            lig_props=props
        )

        pred_lig_node, pred_lig_pos, pred_lig_halfedge = preds["pred"]
        pred_mols_list = split_output_mols(n_mols, pred_lig_node, pred_lig_pos, pred_lig_halfedge, batch_node, batch_halfedge, halfedge_index)
        all_output_predictions += pred_mols_list

    all_output_mol_info = decode_outputs(all_output_predictions)

    for mol_info in all_output_mol_info:
        try:
            rdmol = reconstruct_mol(mol_info)
        except MolReconsError:
            shared_pool.failed.append(mol_info)
            continue 
        mol_info["rdmol"] = rdmol 
        smiles = Chem.MolToSmiles(rdmol)
        mol_info["smiles"] = smiles
        contain_B = re.search(r'B(?![rR]\b)', smiles)
        if "." in smiles:
            shared_pool.failed.append(mol_info)
        else:
            try:
                lig_props = cal_properties(rdmol)
                if not contain_B:
                    vina_task = VinaDockingTask.from_generated_mol(rdmol, prot_fpath)
                    vina_score = vina_task.run(mode='score_only', exhaustiveness=16)
                else:
                    vina_score = [{"affinity": np.nan}]
                mol_info["vina_score"] = vina_score[0]["affinity"]
                mol_info["sa"] = lig_props["sa"]
                mol_info["qed"] = lig_props["qed"]
                mol_info["tpsa"] = lig_props["tpsa"]
                mol_info["logp"] = lig_props["logp"]
                mol_info["mol_score"] = float(mol_info["vina_score"]) - float(mol_info['sa']) - float(mol_info['qed'])    
                shared_pool.finished.append(mol_info)
                
            except Exception as e:
                print("Error", rdmol, e)
                shared_pool.failed.append(mol_info)
                continue

def sample_mols(prot_fpath, lig_ref_fpath, prop_dict, required_mol_number, out_dpath, basename, batch_size, model):

    # constraints
    expected_sa = prop_dict["sa"]
    expected_logp = prop_dict["logp"]
    expected_qed = prop_dict["qed"]
    expected_tpsa = prop_dict["tpsa"]
    expected_affi = prop_dict["affi"]
    props = th.tensor([expected_sa, expected_logp, expected_qed, expected_tpsa, expected_affi]).to(th.float32).to(device)

    # target protein
    protein = Protein(prot_fpath, lig_ref_fpath)
    prot_dict = protein.process_pdb()
    protein.extract_pocket(cutoff=10.0)
    pocket = ProteinPocket(protein.pocket_lines)
    pock_dict = pocket.parse_pocket()
    pock_nfeats = th.cat([get_protein_atom_feat(k).unsqueeze(0) for k in pock_dict["res_atom"]], axis=0)
    pock_pos = th.from_numpy(pock_dict["xyz"])
    shared_pool = EasyDict({
            'failed': [],
            'finished': [],
        })

    num_mols = required_mol_number
    while len(shared_pool.finished) < required_mol_number:
        if len(shared_pool.failed) > 3 * required_mol_number:
            break

        generate_mols(prot_fpath, props, model, pock_nfeats, pock_pos, num_mols, shared_pool, batch_size, device)
        if len(shared_pool.finished) < required_mol_number:
            num_mols = (required_mol_number - len(shared_pool.finished)) * 2
            num_mols = min(num_mols, required_mol_number)
        print(f"finished: {len(shared_pool.finished)}, failed: {len(shared_pool.failed)}")

    sdf_dpath = f"{out_dpath}/{basename}_SDF"
    os.makedirs(sdf_dpath, exist_ok=True)
    mol_list = shared_pool.finished
    sorted_mol_list = sorted(mol_list, key=lambda mol: mol['mol_score'])
    with open(f"{sdf_dpath}/log.txt", "a") as f:
        f.write('number, smiles, sa, qed, vina, score:' + '\n')
        for i, data_finished in enumerate(sorted_mol_list):
            f.write(str(i) + ', ' + data_finished['smiles'] + ', ' + str(data_finished['sa']) + ', ' + 
                    str(data_finished['qed']) + ', ' + str(data_finished['vina_score']) + ', ' + str(data_finished['mol_score']) + '\n')

    with open(f"{out_dpath}/SMILES.txt", "a") as smiles_f:
        for i, data_finished in enumerate(sorted_mol_list):
            smiles_f.write(data_finished['smiles'] + '\n')
            rdmol = data_finished['rdmol']
            try:
                Chem.MolToMolFile(rdmol, f"{sdf_dpath}/{i}.sdf")
            except:
                continue

    pool = shared_pool.copy()
    th.save(pool, f"{out_dpath}/samples_{basename}.pt")

if __name__ == "__main__":
    d = "Generating molecules ..."

    parser = argparse.ArgumentParser(description=d, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("-data_dpath", type=str, default="PDBbind2020_pagdiff_features.npy",
                         help="Path to the input feature file for training")
    parser.add_argument("-split_fpath", type=str, default="data_split.npy",
                         help="Path to the dataset split file (train/val/test indices).")
    parser.add_argument("-config_fpath", type=str, default="config.yml",
                         help="Path to the PagDiff configuration file.")
    parser.add_argument("-model_fpath", type=str, default="protein_3d_info.npy",
                         help="Input. The file path for the 3d strctural information of proteins.")
    parser.add_argument("-batch_size", type=int, default=64,
                        help="Input. Batch size")
    parser.add_argument("-num_mols", type=int, default=100,
                        help="Input. Batch size")
    parser.add_argument("-device", type=str, default="cuda:0",
                        help="Input. The device: cuda or cpu.")
    parser.add_argument("-out_dpath", type=str, default="outputs",
                        help="Output.")
    args = parser.parse_args()

    device = args.device
    with open(args.config_fpath) as f:
        config = yaml.safe_load(f)
    molgeo_config = config["molgeo"]
    pagdiff_config = config["pagdiff"]["train"]
    prop_dict = config["pagdiff"]["sampling_props"]

    molgeo_model = LigandGeometricMDN(
        config=molgeo_config
    ).to(device)
    #molgeo_model.load_state_dict(th.load(args.molgeo_fpath, map_location=device))
    for p in molgeo_model.parameters():
        p.requires_grad = False

    model = PocketAwareDiffusion(
        config=pagdiff_config,
        molgeo_model=molgeo_model,
        molgeo_weight=None,
        device=device
    ).to(device)

    model_state = th.load(args.model_fpath, map_location=device)
    model.load_state_dict(model_state)

    os.makedirs(args.out_dpath, exist_ok=True)
    split_dict = np.load(args.split_fpath, allow_pickle=True).item()
    test_keys = split_dict["test"]

    for code in test_keys:
        print(code)
      
        prot_fpath = f"{args.data_dpath}/{code}/{code}_protein_noHETATM.pdb"
        lig_ref_fpath = f"{args.data_dpath}/{code}/{code}_ligand.pdb"
        
        sample_mols(prot_fpath=prot_fpath,
                    lig_ref_fpath=lig_ref_fpath,
                    prop_dict=prop_dict,
                    required_mol_number=args.num_mols,
                    out_dpath=args.out_dpath,
                    basename=code,
                    batch_size=args.batch_size,
                    model=model,
                    )  
