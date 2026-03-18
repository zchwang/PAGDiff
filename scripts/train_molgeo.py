import os, sys
import yaml
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch as th
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from models.molgeo_utils import run_a_training_epoch, run_an_eval_epoch, EarlyStopping, write_logfile
from argparse import RawDescriptionHelpFormatter
from models.molgeo_model import LigandGeometricMDN
import argparse
import datetime


class Datasets(Dataset):
    def __init__(self, keys, atom_feats, pos_list, edge_feats, edge_index, angle_bond_index, angle, dihedral_bond_index, dihedral):

        self.keys = keys
        self.atom_feats = atom_feats
        self.pos_list = pos_list
        self.edge_feats = edge_feats
        self.edge_index = edge_index
        self.angle_bond_index = angle_bond_index
        self.angle = angle
        self.dihedral_bond_index = dihedral_bond_index 
        self.dihedral = dihedral

    def __getitem__(self, idx):
        return self.keys[idx], self.atom_feats[idx], self.pos_list[idx], self.edge_feats[idx], self.edge_index[idx], self.angle_bond_index[idx], self.angle[idx], \
            self.dihedral_bond_index[idx], self.dihedral[idx]
    
    def __len__(self):
        return len(self.keys)
    
    def data_collate(self, data):
        keys, atom_feats, pos, halfedge_feats, halfedge_index, angle_bond_index, angle, dihedral_bond_index, dihedral = zip(*data)

        final_halfedge_index = []
        final_angle_bond_index = []
        final_dihedral_bond_index = []
        _atom_count = 0
        _bond_count = 0
        for num, (n_feat, e_feat, _edge_index, _angle_bondidx, _dihedral_bondidx) in enumerate(zip(
                    atom_feats, halfedge_feats, halfedge_index, angle_bond_index, dihedral_bond_index)):
            
            final_halfedge_index.append(_edge_index + _atom_count)
            final_angle_bond_index.append(_angle_bondidx + _bond_count)
            final_dihedral_bond_index.append(_dihedral_bondidx + _bond_count)

            _atom_count += len(n_feat)
            _bond_count += len(e_feat)

        atom_feats = th.cat(atom_feats, axis=0).to(th.float32)
        pos = th.cat(pos, axis=0).to(th.float32)
        halfedge_feats = th.cat(halfedge_feats, axis=0).to(th.float32)
        halfedge_index = th.cat(final_halfedge_index, axis=1).to(th.int64)
        angle_bond_index = th.cat(final_angle_bond_index, axis=0).to(th.int64)
        angle = th.cat(angle, axis=0).to(th.float32)
        dihedral_bond_index = th.cat(final_dihedral_bond_index, axis=0).to(th.int64)
        dihedral = th.cat(dihedral, axis=0).to(th.float32)

        return {"keys": keys, "atom_feats": atom_feats, "pos": pos, "halfedge_index": halfedge_index, "halfedge_feats": halfedge_feats,
                "angle_halfedge_index": angle_bond_index, "angle": angle,
                "dihedral_halfedge_index": dihedral_bond_index, "dihedral": dihedral}

class LigandDataset():
    def __init__(self, fpath, split_fpath, batch_size, num_atomtypes=23, num_edgetypes=5):
        self.batch_size = batch_size
        self.num_atomtypes = num_atomtypes
        self.num_edgetypes = num_edgetypes
        self.lig_dict = np.load(fpath, allow_pickle=True).item()
        self.split_dict = np.load(split_fpath, allow_pickle=True).item()

    def convert_one_hot(self, index_list, num_classes):
        index_tensor = th.tensor(index_list)
        onehot_mtx = F.one_hot(index_tensor.to(th.int64), num_classes)

        return onehot_mtx

    def process_feats(self, keys, shuffle=False):
        final_keys = []
        atom_feats = []
        halfedge_feats = []
        halfedge_index_list = []
        pos_list = []
        bond_angle_list = []
        dihedral_list = []

        angle_bond_index_list = []
        dihedral_bond_index_list = []
        for num, k in enumerate(keys):
            try:
                d = self.lig_dict[k]
            except KeyError:
                continue
            final_keys.append(k)
            ele_idx = d["ele_idx"]
            atom_onehot_mtx = self.convert_one_hot(ele_idx, self.num_atomtypes)
            halfedge_index = th.from_numpy(d["halfedge_index"])
            halfbond_idx = th.from_numpy(d["halfbond_types"])
            halfbond_onehot_mtx = self.convert_one_hot(halfbond_idx, self.num_edgetypes)
            pos = th.from_numpy(d["pos"])
            bond_angle_bondidx_dict = d["bond_angle_bondidx_dict"]
            angle_bond1 = th.from_numpy(bond_angle_bondidx_dict["bond_1"])
            angle_bond2 = th.from_numpy(bond_angle_bondidx_dict["bond_2"])
            angle_bond_index_list.append(th.cat([angle_bond1.reshape(-1, 1), angle_bond2.reshape(-1, 1)], axis=-1))

            bond_angle = th.from_numpy(d["bond_angle"])
            dihedral_bondidx_dict = d["dihedral_bondidx_dict"]
            dih_bond1 = th.from_numpy(dihedral_bondidx_dict["bond_1"])
            dih_bond2 = th.from_numpy(dihedral_bondidx_dict["bond_2"])
            dih_bond3 = th.from_numpy(dihedral_bondidx_dict["bond_3"])
            dihedral_bond_index_list.append(th.cat([dih_bond1.reshape(-1, 1), dih_bond2.reshape(-1, 1), dih_bond3.reshape(-1, 1)], axis=-1))
            dihedral = th.from_numpy(d["dihedral"])

            atom_feats.append(atom_onehot_mtx)
            halfedge_feats.append(halfbond_onehot_mtx)
            pos_list.append(pos)
            bond_angle_list.append(bond_angle)
            dihedral_list.append(dihedral)
            halfedge_index_list.append(halfedge_index)
        
        dataset = Datasets(final_keys, atom_feats, pos_list, halfedge_feats, halfedge_index_list, angle_bond_index_list, bond_angle_list, 
                           dihedral_bond_index_list, dihedral_list)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, collate_fn=dataset.data_collate, num_workers=2)

        return dataloader 
    
    def get_dataloader(self):
        train_keys = self.split_dict["train"]
        valid_keys = self.split_dict["valid"]
        train_dataloader = self.process_feats(train_keys, True)
        valid_dataloader = self.process_feats(valid_keys, False)
    
        return train_dataloader, valid_dataloader
        
if __name__ == "__main__":
    d = "Training ..."
    parser = argparse.ArgumentParser(description=d, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("-feat_fpath", type=str, default="train_esm.pkl",
                         help="Input. The path of training data.")
    parser.add_argument("-split_fpath", type=str, default="train_esm.pkl",
                         help="Input. The path of training data.")
    parser.add_argument("-config_fpath", type=str, default="protein_3d_info.npy",
                         help="Input. The file path for the 3d strctural information of proteins.")
    parser.add_argument("-epochs", type=int, default=150,
                        help="Input. Epochs")
    parser.add_argument("-device", type=str, default="cuda",
                        help="Input. The device: cuda or cpu.")
    parser.add_argument("-out_dpath", type=str, default="molgeo_output",
                        help="Input. The device: cuda or cpu.")
    args = parser.parse_args()
    
    with open(args.config_fpath, "r") as f:
        config = yaml.safe_load(f)["molgeo"]
    feat_fpath = args.feat_fpath
    split_fpath = args.split_fpath
    epochs = args.epochs 
    device = args.device
    out_dpath = args.out_dpath
    os.makedirs(out_dpath, exist_ok=True)
    patience = 20
    min_delta = 0.001

    dataset = LigandDataset(feat_fpath, split_fpath, config["batch_size"])
    train_dataloader, valid_dataloader = dataset.get_dataloader()
    model = LigandGeometricMDN(config=config).to(device)
    optimizer = th.optim.AdamW(model.parameters(), lr=config["lr"], betas=(0.9, 0.999), weight_decay=1e-5)

    if os.path.exists(f"{out_dpath}/cur_state.pth"):
        ckp = th.load(f"{out_dpath}/cur_state.pth", map_location=device)
        model.load_state_dict(ckp["model"])
        optimizer.load_state_dict(ckp["optimizer"])

    record_data = []
    init_epoch = 0
    if os.path.exists(f"{out_dpath}/logfile"):
        log = pd.read_csv(f"{out_dpath}/logfile", index_col=0)
        record_data = log.values.tolist()
        init_epoch = int(record_data[-1][0] + 1)

    start_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    best_results = None
    stop = EarlyStopping(patience, min_delta)
    for epoch in range(init_epoch, epochs):
        train_loss = run_a_training_epoch(model, train_dataloader, optimizer, device)
        valid_loss = run_an_eval_epoch(model, valid_dataloader, device)
        is_bestmodel, stopping = stop.check(epoch, valid_loss[-1])
        record_data.append(np.concatenate([np.array([epoch]), train_loss, valid_loss], axis=0))
        write_logfile(epoch, record_data, f"{out_dpath}/logfile")

        th.save({"model": model.state_dict(),
                 "optimizer": optimizer.state_dict()},
                 f"{out_dpath}/cur_state.pth")
        
        if is_bestmodel == True:
            bestmodel = model.state_dict().copy()
            th.save(bestmodel, f"{out_dpath}/saved_model.pth")
            best_results = valid_loss.reshape(1, -1) 
        if stopping == True or epoch == (epochs-1):
            print("EarlyStopping !")
            break
        
    end_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(f"{out_dpath}/time_running.dat", 'w') as f:
        f.writelines('Start Time:  ' + start_time + '\n')
        f.writelines('End Time:  ' + end_time)
