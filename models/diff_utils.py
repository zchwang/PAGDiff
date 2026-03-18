import torch as th
import torch.nn.functional as F
import numpy as np
import os
import pandas as pd
from scipy.optimize import linear_sum_assignment

all_res_atom_dict = {
    "G": ["N", "CA", "C", "O"],
    "A": ["N", "CA", "C", "O", "CB"],
    "V": ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
    "L": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    "I": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    "F": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "P": ["N", "CA", "C", "O", "CB", "CG", "CD"],
    "S": ["N", "CA", "C", "O", "CB", "OG"],
    "T": ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    "H": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "W": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "C": ["N", "CA", "C", "O", "CB", "SG"],
    "D": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    "E": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    "K": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    "Y": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "M": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    "N": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    "Q": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    "R": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"]

}

def get_all_res_atom_dict():
    final_dict = {}
    atom_idx = -1
    for res, atom_list in all_res_atom_dict.items():
        for atom in atom_list:
            key = f"{res}-{atom}"
            if key not in ["V-CG2", "L-CD2", "F-CD2", "F-CE2", "Y-CD2", "Y-CE2"]:
                atom_idx += 1
            final_dict[key] = atom_idx
    return final_dict

def index_to_log_onehot(x, num_classes):
    assert x.max().item() < num_classes, f"Error: {x.max().item()} >= {num_classes}"
    x_one_hot = F.one_hot(x, num_classes)
    log_x = th.log(x_one_hot.float().clamp(min=1e-30))
    return log_x

def extract(coef, t, batch, ndim=2):
    out = coef[t][batch]
    if ndim == 1:
        return out
    elif ndim == 2:
        return out.unsqueeze(-1)
    elif ndim == 3:
        return out.unsqueeze(-1).unsqueeze(-1)
    else:
        raise NotImplementedError('ndim > 3')
    
def log_add_exp(a, b):
    maximum = th.max(a, b)
    return maximum + th.log(th.exp(a - maximum) + th.exp(b - maximum))

def log_sample_categorical(logits):
    uniform = th.rand_like(logits)
    gumbel_noise = -th.log(-th.log(uniform + 1e-30) + 1e-30)
    sample_index = (gumbel_noise + logits).argmax(dim=-1)
    return sample_index

def categorical_kl(log_prob1, log_prob2):
    kl = (log_prob1.exp() * (log_prob1 - log_prob2)).sum(dim=-1)
    return kl

def log_categorical(log_x_start, log_prob):
    return (log_x_start.exp() * log_prob).sum(dim=-1)

def make_data_placeholder(n_nodes_list, device):
    batch_node = np.concatenate([np.full(n_nodes, i) for i, n_nodes in enumerate(n_nodes_list)])
    halfedge_index = []
    batch_halfedge = []
    idx_start = 0
    for i_mol, n_nodes in enumerate(n_nodes_list):
        halfedge_index_this_mol = th.triu_indices(n_nodes, n_nodes, offset=1)
        halfedge_index.append(halfedge_index_this_mol + idx_start)
        n_edges_this_mol = len(halfedge_index_this_mol[0])
        batch_halfedge.append(np.full(n_edges_this_mol, i_mol))
        idx_start += n_nodes
    
    batch_node = th.from_numpy(batch_node).to(th.int64)
    batch_halfedge = th.from_numpy(np.concatenate(batch_halfedge)).to(th.int64)
    halfedge_index = th.cat(halfedge_index, axis=1).to(th.int64)
    
    batch_node = batch_node.to(device)
    batch_halfedge = batch_halfedge.to(device)
    halfedge_index = halfedge_index.to(device)

    return batch_node, halfedge_index, batch_halfedge


def match_output_hungarian(pred_node, node_label, pred_pos, pos_label, node_batch):
    with th.no_grad():
        final_pred_index = []
        final_label_index = []
        _atom_counts = 0
        for idx in th.unique(node_batch):
            mask = (node_batch==idx)
            _pred_node = pred_node[mask]
            _label_node = node_label[mask]
            _pred_pos = pred_pos[mask]
            _label_pos = pos_label[mask]

            type_cost = 1.0 - th.matmul(_pred_node, _label_node)
            pos_cost = th.cdist(_pred_pos, _label_pos, p=2)
            total_cost = (type_cost + pos_cost).cpu().numpy()

            row_idx, col_idx = linear_sum_assignment(total_cost)
            final_pred_index.append(row_idx + _atom_counts)
            final_label_index.append(col_idx + _atom_counts)

            _atom_counts += len(_pred_node)
        
        final_pred_index = th.tensor(final_pred_index).to(th.int64).to(pred_node.device)
        final_label_index = th.tensor(final_label_index).to(th.int64).to(pred_node.device)

        return final_pred_index, final_label_index

