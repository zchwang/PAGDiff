import numpy as np
import pandas as pd
import os, sys
import torch as th
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Crippen
from rdkit.Chem.QED import qed
from rdkit.Contrib.SA_Score import sascorer
from tqdm import tqdm
import re
from utils.evaluation.atom_num_config import CONFIG
import os, subprocess
from scipy import spatial
from rdkit import Geometry
from copy import deepcopy
import itertools
import random
import string

def get_random_seed():
    ascii = string.ascii_lowercase
    digits = string.digits 
    characters = ascii + digits

    random_name = "".join(random.choices(characters, k=12))

    return random_name

defined_ele_list = ["B-False-SP2", "B-False-SP3", "C-True-SP2", "C-False-SP3", "C-False-SP2", "C-False-SP",
            "N-True-SP2", "N-False-SP2", "N-False-SP3", "N-False-SP", "O-False-SP2", "O-False-SP3", "O-True-SP2",
            "P-False-SP3", "P-False-SP3D", "S-False-SP3", "S-True-SP2", "S-False-SP2", "S-False-SP3D2",
            "F-False-SP3", "Cl-False-SP3", "Br-False-SP3", "I-False-SP3", "DU"]
#defined_ele_list = ["C", "N", "O", "P", "S", "F", "Cl", "Br", "I", "DU"]
defined_bonds = ["OTH", Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
                        Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]

def get_protein_atom_feat(res_atom):
    all_defined_res = ["G", "A", "V", "L", "I", "F", "P", "S", "T", "H",
                                "W", "C", "D", "E", "K", "Y", "M", "N", "Q", "R"]
    all_defined_ele = ["C", "N", "O", "S"]
    res, atom = res_atom.split("-")
    res_one_hot = th.zeros(len(all_defined_res), dtype=th.float32)
    atom_one_hot = th.zeros(len(all_defined_ele), dtype=th.float32)
    res_one_hot[all_defined_res.index(res)] = 1.
    atom_one_hot[all_defined_ele.index(atom[0])] = 1.
    
    if atom in ["N", "CA", "C", "O", "OXT"]:
        location_one_hot = th.tensor([1, 0])
    else:
        location_one_hot = th.tensor([0, 1])
    prot_atom_coding = th.cat([res_one_hot, atom_one_hot, location_one_hot], axis=-1)
    return prot_atom_coding

def make_batch(atom_number_list, interval=100):
    atom_number_bin = []
    src = [x for x in range(0, len(atom_number_list), interval)]
    for step, i in enumerate(src):
        if step == len(src) - 1:
            atom_number_bin.append(atom_number_list[i:])
        else:
            atom_number_bin.append(atom_number_list[i:i+interval])
    return atom_number_bin

def make_pocket_batch(pock_nfeats, pock_pos, n_mols, device):
    node_number = len(pock_nfeats)
    pock_pos = pock_pos.repeat(n_mols, 1).to(th.float32).to(device)
    pock_nfeats = pock_nfeats.repeat(n_mols, 1).to(th.float32).to(device)
    pock_n_batch = th.from_numpy(np.concatenate([np.full(node_number, idx) for idx in range(n_mols)], axis=0)).to(th.int64).to(device)

    return pock_n_batch, pock_nfeats, pock_pos

def fix_valence(mol):
    mol = deepcopy(mol)
    fixed = False
    cnt_loop = 0
    while True:
        try:
            Chem.SanitizeMol(mol)
            fixed = True
            break
        except Exception as e:
            if "AtomValenceException" in str(e):
                err = e
            else:
                return mol, False # from HERE: rerun sample
        cnt_loop += 1
        if cnt_loop > 100:
            break
        N4_valence = re.compile(u"Explicit valence for atom # ([0-9]{1,}) N, 4, is greater than permitted")
        index = N4_valence.findall(err.args[0])
        if len(index) > 0:
            mol.GetAtomWithIdx(int(index[0])).SetFormalCharge(1)
    return mol, fixed

def get_all_subsets(ring_list):
    all_sub_list = []
    for n_sub in range(len(ring_list)+1):
        all_sub_list.extend(itertools.combinations(ring_list, n_sub))
    return all_sub_list

def get_ring_sys(mol):
    all_rings = Chem.GetSymmSSSR(mol)
    if len(all_rings) == 0:
        ring_sys_list = []
    else:
        ring_sys_list = [all_rings[0]]
        for ring in all_rings[1:]:
            form_prev = False
            for prev_ring in ring_sys_list:
                if set(ring).intersection(set(prev_ring)):
                    prev_ring.extend(ring)
                    form_prev = True
                    break
            if not form_prev:
                ring_sys_list.append(ring)
    ring_sys_list = [list(set(x)) for x in ring_sys_list]
    return ring_sys_list

def fix_aromatic(mol, strict=False):
    mol_orig = mol
    atomatic_list = [a.GetIdx() for a in mol.GetAromaticAtoms()]
    N_ring_list = []
    S_ring_list = []
    for ring_sys in get_ring_sys(mol):
        if set(ring_sys).intersection(set(atomatic_list)):
            idx_N = [atom for atom in ring_sys if mol.GetAtomWithIdx(atom).GetSymbol() == 'N']
            if len(idx_N) > 0:
                idx_N.append(-1) # -1 for not add to this loop
                N_ring_list.append(idx_N)
            idx_S = [atom for atom in ring_sys if mol.GetAtomWithIdx(atom).GetSymbol() == 'S']
            if len(idx_S) > 0:
                idx_S.append(-1) # -1 for not add to this loop
                S_ring_list.append(idx_S)
    # enumerate S
    fixed = False
    if strict:
        S_ring_list = [s for ring in S_ring_list for s in ring if s != -1]
        permutation = get_all_subsets(S_ring_list)
    else:
        permutation = list(itertools.product(*S_ring_list))
    for perm in permutation:
        mol = deepcopy(mol_orig)
        perm = [x for x in perm if x != -1]
        for idx in perm:
            mol.GetAtomWithIdx(idx).SetFormalCharge(1)
        try:
            if strict:
                mol, fixed = fix_valence(mol)
            Chem.SanitizeMol(mol)
            fixed = True
            break
        except:
            continue
    # enumerate N
    if not fixed:
        if strict:
            N_ring_list = [s for ring in N_ring_list for s in ring if s != -1]
            permutation = get_all_subsets(N_ring_list)
        else:
            permutation = list(itertools.product(*N_ring_list))
        for perm in permutation:  # each ring select one atom
            perm = [x for x in perm if x != -1]
            # print(perm)
            actions = itertools.product([0, 1], repeat=len(perm))
            for action in actions: # add H or charge
                mol = deepcopy(mol_orig)
                for idx, act_atom in zip(perm, action):
                    if act_atom == 0:
                        mol.GetAtomWithIdx(idx).SetNumExplicitHs(1)
                    else:
                        mol.GetAtomWithIdx(idx).SetFormalCharge(1)
                try:
                    if strict:
                        mol, fixed = fix_valence(mol)
                    Chem.SanitizeMol(mol)
                    fixed = True
                    break
                except:
                    continue
            if fixed:
                break
    return mol, fixed

def split_output_mols(n_mols, pred_lig_node, pred_lig_pos, pred_lig_halfedge, batch_node, batch_halfedge, halfedge_index):
    pred_mols = []
    atom_counts = 0
    for idx in range(n_mols):
        lig_node = pred_lig_node[batch_node==idx]
        lig_pos = pred_lig_pos[batch_node==idx]
        lig_halfedge = pred_lig_halfedge[batch_halfedge==idx]

        lig_halfedge_index = (halfedge_index.T[batch_halfedge==idx] - atom_counts)
        pred_mols.append({
            "atom_prob": lig_node,
            "atom_pos": lig_pos,
            "halfedge_prob": lig_halfedge,
            "halfedge_index": lig_halfedge_index.T
        })

        atom_counts += len(lig_node)
    return pred_mols

def decode_outputs(all_output_predictions):
    all_mol_info_list = []
    for pred_dict in all_output_predictions:
        atom_pred = pred_dict["atom_prob"].cpu().numpy()
        atom_pos = pred_dict["atom_pos"].cpu().numpy()
        halfedge_pred = pred_dict["halfedge_prob"].cpu().numpy()
        init_halfedge_index = pred_dict["halfedge_index"].cpu().numpy()  # [2, M]
        K_atom = atom_pred.shape[1]
        mask_atom = K_atom - 1
        mask_edge = 0

        atom_prob, atom_idx = atom_pred.max(axis=1), atom_pred.argmax(axis=1)
        valid_atom_mask = atom_idx != mask_atom
        valid_atom_indices = np.where(valid_atom_mask)[0]
        # old -> new index mapping
        new_index = -np.ones(len(atom_idx), dtype=int)
        new_index[valid_atom_indices] = np.arange(len(valid_atom_indices))

        elements = [
            defined_ele_list[int(idx)].split("-")[0]
            for idx in atom_idx[valid_atom_mask]
        ]
        atom_pos = atom_pos[valid_atom_mask]
        atom_prob = atom_prob[valid_atom_mask]

        halfedge_prob, halfedge_idx = halfedge_pred.max(axis=1), halfedge_pred.argmax(axis=1)
        src, dst = init_halfedge_index

        valid_bond_mask = (
            (halfedge_idx != mask_edge) &
            valid_atom_mask[src] &
            valid_atom_mask[dst]
        )

        src = src[valid_bond_mask]
        dst = dst[valid_bond_mask]
        halfbond_types = halfedge_idx[valid_bond_mask]
        halfbond_prob = halfedge_prob[valid_bond_mask]

        # remap atom indices
        src = new_index[src]
        dst = new_index[dst]

        halfbond_index = np.stack([src, dst], axis=0)

        bond_prob = np.concatenate([halfbond_prob, halfbond_prob], axis=0)
        bond_type = np.concatenate([halfbond_types, halfbond_types], axis=0)
        bond_index = np.concatenate([halfbond_index, halfbond_index[::-1]], axis=-1)

        all_mol_info_list.append(
            {"element": elements,
             "atom_pos": atom_pos,
             "bond_type": bond_type,
             "bond_index": bond_index,
             "atom_prob": atom_prob,
             "bond_prob": bond_prob}
        )

    return all_mol_info_list

def split_output_trajs(n_mols, lig_node_traj, lig_pos_traj, lig_halfedge_traj, batch_node, batch_halfedge):
    pred_trajs = []
    for idx in range(n_mols):
        node_traj = lig_node_traj[:, batch_node==idx, :]
        pos_traj = lig_pos_traj[:, batch_node==idx, :]
        halfedge_traj = lig_halfedge_traj[:, batch_halfedge==idx, :]
        pred_trajs.append(
            {"atom_types": node_traj,
             "atom_pos": pos_traj,
             "halfedge_types": halfedge_traj}
        )
    return pred_trajs

def save_pdb_file(mol_list, out_dpath):
    for mol_idx, mol_d in enumerate(mol_list):
        atom_types_onehot = mol_d["atom_types"]
        atom_pos = mol_d["atom_pos"]
        atom_types_index = atom_types_onehot.argmax(axis=1)
        with open(f"{out_dpath}/mol-{mol_idx}.pdb", "w") as f:
            for num, (idx, pos) in enumerate(zip(atom_types_index, atom_pos)):
                ele = defined_ele_list[idx].split("-")[0]
                x, y, z = pos
                line = "ATOM%7s%5s%4s%2s%4s%12s%8s%8s%6s%6s%12s" % (
                        str(num + 1), ele, "LIG", "A", "1", "%.3f" % x, "%.3f" % y, "%.3f" % z, "1.00", "0.00", ele)
                f.writelines(line + "\n")

class MolReconsError(Exception):
    pass

def reconstruct_mol(mol_info, check_validity=True):

    elements, atom_pos, bond_index, bond_types = mol_info["element"], mol_info["atom_pos"], mol_info["bond_index"], mol_info["bond_type"]
    atom_pos = atom_pos.astype(np.float64)

    rd_mol = Chem.RWMol()
    rd_conf = Chem.Conformer(len(elements))
    for i, ele in enumerate(elements):
        atom = Chem.Atom(ele)
        rd_mol.AddAtom(atom)
        coord = Geometry.Point3D(*atom_pos[i])
        rd_conf.SetAtomPosition(i, coord)
    rd_mol.AddConformer(rd_conf)

    for i, type_this in enumerate(bond_types):
        node_u, node_v = int(bond_index[0][i]), int(bond_index[1][i])
        if node_u < node_v:
            if type_this == 1:
                rd_mol.AddBond(node_u, node_v, Chem.BondType.SINGLE)
            elif type_this == 2:
                rd_mol.AddBond(node_u, node_v, Chem.BondType.DOUBLE)
            elif type_this == 3:
                rd_mol.AddBond(node_u, node_v, Chem.BondType.TRIPLE)
            elif type_this == 4:
                rd_mol.AddBond(node_u, node_v, Chem.BondType.AROMATIC)
            else:
                raise Exception('unknown bond order {}'.format(type_this))
    
    mol = rd_mol.GetMol()
     
    if check_validity:
        try:
            Chem.SanitizeMol(mol)
            fixed = True
        except Exception as e:
            fixed = False
        
        if not fixed:
            try:
                Chem.Kekulize(deepcopy(mol))
            except Exception as e:
                err = e
                if 'Unkekulized' in err.args[0]:
                    mol, fixed = fix_aromatic(mol)

        # valence error for N 
        if not fixed:
            mol, fixed = fix_valence(mol)
            
        if not fixed:
            mol, fixed = fix_aromatic(mol, True)
            
        try:
            Chem.SanitizeMol(mol)
        except Exception as e:
            raise MolReconsError()
            
    return mol

"""
def reconstruct_mol(atom_types_onehot, atom_pos, halfedge_types_onehot, add_H=False, is_3d=True):
    
    #atom_types_onehot = mol_dict["atom_types"]
    #halfedge_types_onehot = mol_dict["halfedge_types"]
    atom_types_index = atom_types_onehot.argmax(axis=1)
    halfedge_types_index = halfedge_types_onehot.argmax(axis=1)
    u_array, v_array = np.triu_indices(len(atom_types_index), k=1)

    rw_mol = Chem.RWMol()
    for i, idx in enumerate(atom_types_index):
        atom = Chem.Atom(defined_ele_list[idx].split("-")[0])
        rw_mol.AddAtom(atom)

    for i, idx in enumerate(halfedge_types_index):
        node_i, node_j = int(u_array[i]), int(v_array[i])
        if idx != 0:
            rw_mol.AddBond(node_i, node_j, defined_bonds[idx])
    
    rw_mol = rw_mol.GetMol()

    if is_3d:
        conf = Chem.Conformer(len(atom_types_index))
        for i, (x, y, z) in enumerate(atom_pos):
            conf.SetAtomPosition(i, (float(x), float(y), float(z)))
        #conf.Set3D(True)
        rw_mol.AddConformer(conf, assignId=True)            
    else:
        AllChem.Compute2DCoords(rw_mol)
    
    if add_H:
        try:
            rw_mol = Chem.AddHs(rw_mol)
            return rw_mol
        except Exception as e:
            return None
    return rw_mol
"""

def reconstruct_mol_from_traj(mol_dict_list):
    
    all_mol_traj_list = []
    for mol_dict in mol_dict_list:
        #try:
        node_traj = mol_dict["atom_types"]
        pos_traj = mol_dict["atom_pos"]
        halfedge_traj = mol_dict["halfedge_types"]
        N_mols = len(node_traj)
       
        _this_mol_traj_list = []
        for n in range(N_mols):
            this_mol_atoms = node_traj[n] # [N_timesteps, N_atoms, num_types]
            this_mol_halfedge = halfedge_traj[n]
            this_mol_pos = pos_traj[n] 
            mol = reconstruct_mol(this_mol_atoms, this_mol_pos, this_mol_halfedge)
            _this_mol_traj_list.append(mol)
            #traj_dict[f"mol-{n}"] = this_mol_list
        all_mol_traj_list.append(_this_mol_traj_list)
       
        #except Exception as e:
        #    print("Error when writing trajectory ...", e)

    return all_mol_traj_list


"""    
def sdf_from_mol(mol_list, out_dpath):
    for num, mol in enumerate(mol_list):
        try:
            wt = Chem.SDWriter(f"{out_dpath}/mol-{num}.sdf")
            wt.write(mol)
            wt.close()

        except Exception as e:
            print("Error when writing sdf ... ", e)


def sdf_from_mol(mol_list, out_dpath, add_H=True, threed=True):
    for num, mol in enumerate(mol_list):
        try:
            #Chem.SanitizeMol(mol)
            #if add_H:
            #    mol = Chem.AddHs(mol)
            
            if threed:
                AllChem.EmbedMolecule(mol, AllChem.ETKDG())
                AllChem.UFFOptimizeMolecule(mol)
            else:
                AllChem.Compute2DCoords(mol)

            wt = Chem.SDWriter(f"{out_dpath}/mol-{num}.sdf")
            wt.write(mol)
            wt.close()

        except Exception as e:
            print("Error when writing sdf ... ", e)
"""

def sdf_from_multi_mols(all_mol_traj_list, out_dpath, add_H=True, optim=True):

    for mol_idx, mols in enumerate(all_mol_traj_list):
        wt = Chem.SDWriter(f"{out_dpath}/traj_mol-{mol_idx}.sdf")
        for time, mol in enumerate(mols):
            Chem.SanitizeMol(mol)
            if add_H:
                mol = Chem.AddHs(mol)
            
            if optim:
                AllChem.EmbedMolecule(mol, AllChem.ETKDG())
                AllChem.UFFOptimizeMolecule(mol)
            else:
                AllChem.Compute2DCoords(mol)
            
            mol.SetProp("_Name", f"Timestep-{time}")
            wt.write(mol)
        wt.close()


def cal_sa_score(mol):
    sa_scores = sascorer.calculateScore(mol)
    return sa_scores

def cal_logp(mol):
    logp = Crippen.MolLogP(mol)
    return logp

def cal_tpsa(mol):
    return Chem.rdMolDescriptors.CalcTPSA(mol) 

def cal_properties(mol):
    sa = cal_sa_score(mol)
    sa = (10 - sa) / 9
    logp = cal_logp(mol)
    tpsa = cal_tpsa(mol)
    _qed = qed(mol)
    
    return {"sa": sa, "logp": logp, "tpsa": tpsa, "qed": _qed}

"""
def sample_atoms_number(pock_nfeats, pock_pos, props, required_mol_number, number_sampler_model, device):
  
    pock_batch = th.zeros(len(pock_nfeats)).to(th.int64).to(device)
    pock_nfeats = pock_nfeats.to(th.float32).to(device)
    pock_pos = pock_pos.to(th.float32).to(device)
    props = props.unsqueeze(0)
    with th.no_grad():
        pred_pi, pred_sigma, pred_mu = number_sampler_model(pock_nfeats, pock_pos, pock_batch, props)
        pred_pi = pred_pi.cpu()
        pred_sigma = pred_sigma.cpu()
        pred_mu = pred_mu.cpu()

    all_sampled_number = []
    num_mols = required_mol_number
    round_number = 0
    while len(all_sampled_number) < required_mol_number:
        if round_number == 10:
            break

        sampled_k = th.multinomial(pred_pi, num_samples=num_mols, replacement=True)  
        sampled_mu = pred_mu.gather(1, sampled_k)
        sampled_sigma = pred_sigma.gather(1, sampled_k)

        standard_normal_sample = th.randn_like(sampled_mu)
        sampled_value = sampled_mu + sampled_sigma * standard_normal_sample
        sampled_value = th.round(sampled_value)[0].numpy().astype(np.int64)

        _select_value = [x for x in sampled_value if x >= 7 and x < 70]
        all_sampled_number += _select_value
        if len(all_sampled_number) < required_mol_number:
            num_mols = (required_mol_number - len(all_sampled_number)) * 2

        round_number += 1
    
    if len(all_sampled_number) < required_mol_number:
        _select_value = np.random.choice(np.arange(7, 70), 
                                         size=required_mol_number-len(all_sampled_number),
                                         replace=True)
        all_sampled_number += _select_value
    
    all_sampled_number = [int(x) for x in all_sampled_number]

    return all_sampled_number

"""

def get_pocket_size(pocket_pos):
    aa_dist = spatial.distance.pdist(pocket_pos, metric="euclidean")
    aa_dist_sort = np.sort(aa_dist)[::-1]
    return np.median(aa_dist_sort[:10])

def get_bin_idx(pocket_size):
    bounds = CONFIG["bounds"]
    for i in range(len(bounds)):
        if bounds[i] > pocket_size:
            return i
    return len(bounds)

def sample_atom_num(pocket_size):
    bin_idx = get_bin_idx(pocket_size)
    num_atom_list, prob_list = CONFIG["bins"][bin_idx]
    atom_num = np.random.choice(num_atom_list, p=prob_list)
    #return np.array([15]).astype(np.int64)[0]
    return atom_num