from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
import torch as th
import torch.nn.functional as F

# load datasets
class Datasets(Dataset):
    def __init__(self, keys, pock_atom_feats, pock_atom_xyz, lig_n_feats, lig_e_index, lig_e_feats, lig_pos, lig_props):
        self.keys = keys
        self.pock_atom_feats = pock_atom_feats
        self.pock_atom_xyz = pock_atom_xyz
        self.lig_n_feats = lig_n_feats 
        self.lig_e_index = lig_e_index 
        self.lig_e_feats = lig_e_feats
        self.lig_pos = lig_pos
        self.lig_props = lig_props
        
    def __getitem__(self, idx):
        return self.keys[idx], self.pock_atom_feats[idx], self.pock_atom_xyz[idx], \
            self.lig_n_feats[idx], self.lig_e_index[idx], self.lig_e_feats[idx], self.lig_pos[idx], self.lig_props[idx]

    def __len__(self):
        return len(self.keys)
    
    def data_collate(self, data):
        keys, pock_atom_feat, pock_atom_xyz, lig_nfeats, lig_e_index, lig_efeats, lig_pos, lig_props = zip(*data)
        lig_batch_list, lig_e_index_list, lig_e_batch, pock_atom_batch = [], [], [], []
        _lig_node_number = 0
        _pock_node_number = 0
        for mol_idx, (key, pock_atom, l_nf, l_eidx, l_ef) in enumerate(zip(
            keys, pock_atom_feat, lig_nfeats, lig_e_index, lig_efeats)):
            
            pock_atom_batch += [mol_idx] * len(pock_atom)
            lig_batch_list += [mol_idx] * len(l_nf)
            lig_e_batch += [mol_idx] * len(l_ef)
            lig_e_index_list.append(l_eidx + _lig_node_number)
            _lig_node_number += len(l_nf)
            _pock_node_number += len(pock_atom)
       
        pock_atom_feat = th.cat(pock_atom_feat).to(th.float32)
        pock_atom_batch = th.tensor(pock_atom_batch).to(th.int64)
        pock_atom_xyz = th.cat(pock_atom_xyz, axis=0).to(th.float32)

        lig_batch = th.tensor(lig_batch_list).to(th.int64)
        lig_nfeats = th.cat(lig_nfeats, axis=0).to(th.int64)
        lig_e_index = th.cat(lig_e_index_list, axis=1).to(th.int64)
        lig_efeats = th.cat(lig_efeats, axis=0).to(th.int64) # [N_edge, ]
        lig_e_batch = th.tensor(lig_e_batch).to(th.int64)

        lig_pos = th.cat(lig_pos, axis=0).to(th.float32)
        lig_props = th.cat(lig_props, axis=0).to(th.float32)

        return {"keys": keys, "pock_atom_feats": pock_atom_feat,"pock_atom_xyz": pock_atom_xyz, 
                "pock_batch": pock_atom_batch, "lig_batch": lig_batch, "lig_nfeats": lig_nfeats, "lig_e_batch": lig_e_batch, "lig_e_index": lig_e_index, "lig_efeats": lig_efeats, "lig_pos": lig_pos, "lig_props": lig_props}

class ProteinLigandDatasets():
    def __init__(self, feat_fpath, split_fpath, batch_size):
        self.feat_dict = np.load(feat_fpath, allow_pickle=True).item()
        self.split_dict = np.load(split_fpath, allow_pickle=True).item()
        self.all_defined_res = ["G", "A", "V", "L", "I", "F", "P", "S", "T", "H",
                                "W", "C", "D", "E", "K", "Y", "M", "N", "Q", "R"]
        self.all_defined_ele = ["C", "N", "O", "S"]

        self.batch_size = batch_size

    def get_protein_atom_feat(self, res_atom):
        res, atom = res_atom.split("-")
        res_one_hot = th.zeros(len(self.all_defined_res), dtype=th.float32)
        atom_one_hot = th.zeros(len(self.all_defined_ele), dtype=th.float32)
        res_one_hot[self.all_defined_res.index(res)] = 1.
        atom_one_hot[self.all_defined_ele.index(atom[0])] = 1.
        
        if atom in ["N", "CA", "C", "O", "OXT"]:
            location_one_hot = th.tensor([1, 0])
        else:
            location_one_hot = th.tensor([0, 1])
        prot_atom_coding = th.cat([res_one_hot, atom_one_hot, location_one_hot], axis=-1)
        return prot_atom_coding

    def process(self, keys, shuffle):
        final_keys = []
    
        all_pock_atom_feats = []
        all_pock_atom_xyz = []
        all_lig_ele_idx = []
        all_lig_edge_index = []
        all_lig_edge_feats = []
        all_lig_pos = []
        all_lig_props = []
        for k in keys:
            if k == "2r1w":
                continue

            try:
                lig_dict = self.feat_dict[k]["ligand"]
                lig_ele_idx = th.from_numpy(np.array(lig_dict["ele_idx"]))
                lig_edge_index = th.from_numpy(lig_dict["halfedge_index"])
                lig_edge_feats = th.from_numpy(lig_dict["halfbond_types"]) 
                lig_pos = th.from_numpy(lig_dict["pos"])
                lig_props = th.from_numpy(lig_dict["props"])
                all_lig_ele_idx.append(lig_ele_idx)
                all_lig_edge_feats.append(lig_edge_feats)
                all_lig_edge_index.append(lig_edge_index)
                all_lig_pos.append(lig_pos)
                all_lig_props.append(lig_props.reshape(1, -1))

                pock_dict = self.feat_dict[k]["pocket"]
                pock_atom_feats = th.cat([self.get_protein_atom_feat(k).unsqueeze(0) for k in pock_dict["res_atom"]], axis=0)
                all_pock_atom_feats.append(pock_atom_feats)
                pock_atom_xyz = th.from_numpy(pock_dict["xyz"])
                all_pock_atom_xyz.append(pock_atom_xyz)
                
                final_keys.append(k)
            except Exception as e:
                print("Error", k, e)

        dataset = Datasets(final_keys, all_pock_atom_feats,
                           all_pock_atom_xyz, all_lig_ele_idx, all_lig_edge_index, all_lig_edge_feats, all_lig_pos, all_lig_props)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, collate_fn=dataset.data_collate, num_workers=2)
        return final_keys, dataloader
    
    def get_dataloader(self):
        train_keys = self.split_dict["train"]
        valid_keys = self.split_dict["valid"]

        final_train_keys, train_dataloader = self.process(train_keys, True)
        final_valid_keys, valid_dataloader = self.process(valid_keys, False)

        return train_dataloader, final_valid_keys, valid_dataloader
