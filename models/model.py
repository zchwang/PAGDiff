import numpy as np
import torch as th
import torch.nn as nn
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment
from torch_scatter import scatter
import torch.nn.functional as F
import itertools
from torch_geometric.nn.pool import knn_graph
#from torch_geometric.nn import radius_graph, knn
from models.diffusion import GaussianSmearing, get_beta_schedule, GeneralCategoricalTransition, center_pock_lig_pos, \
    ContigousTransition, compose, edge_compose
from models.diff_utils import log_sample_categorical
from models.molgeo_utils import von_mises_mixture_loss, mdn_loss_fn
from models.egnn import PocketLigandNetwork
import networkx as nx
import time

class PocketAwareDiffusion(nn.Module):
    def __init__(self, config, molgeo_model, remove_single_axis=False, molgeo_weight=0.001, device="cuda:0"):
        super().__init__()

        self.mdn_model = molgeo_model
        self.remove_single_axis = remove_single_axis
        self.molgeo_weight = molgeo_weight

        pock_n_in_dim = config["pock_n_in_dim"]
        self.init_lig_node_dim = config["in_n_dim"]
        self.init_lig_edge_dim = self.num_edge_types = config["in_e_dim"]
        self.num_timesteps = config["num_timesteps"]
        self.k = config["knn"]
        prop_dim = config["prop_dim"]
        time_dim = config["time_dim"]
        n_hid_dim = config["hid_n_dim"]
        e_hid_dim = config["hid_e_dim"]
        num_gaussians = config["num_gaussians"]

        self.device = device
        self.time_emb = nn.Sequential(
            GaussianSmearing(stop=self.num_timesteps, num_gaussians=time_dim, type_="linear")
        )
        self.prop_lin = nn.Sequential(nn.Linear(prop_dim, prop_dim*2), nn.LayerNorm(prop_dim*2), nn.GELU(),
                                      nn.Linear(prop_dim*2, prop_dim))
        self.lig_node_lin = nn.Sequential(nn.Linear(self.init_lig_node_dim, n_hid_dim-time_dim-prop_dim-1, bias=False))
        self.lig_edge_lin = nn.Sequential(nn.Linear(self.init_lig_edge_dim, e_hid_dim-time_dim-prop_dim, bias=False))
        self.define_betas_alphas()
        self.pock_node_lin = nn.Linear(pock_n_in_dim, n_hid_dim-1, bias=False)
        self.pock_edge_lin = nn.Linear(self.num_edge_types, e_hid_dim, bias=False)
        self.denoiser = PocketLigandNetwork(
            init_n_dim=self.init_lig_node_dim,
            init_e_dim=self.init_lig_edge_dim,
            n_dim=n_hid_dim,
            e_dim=e_hid_dim,
            num_blocks=10,
            num_gaussians=num_gaussians,
            )

    def sample_time(self, num_graphs, max_timestep=1000):
        time_step = th.randint(
            0, max_timestep, size=(num_graphs // 2 + 1,), device=self.device)
        time_step = th.cat(
            [time_step, max_timestep - time_step - 1], dim=0)[:num_graphs] 
        return time_step

    def define_betas_alphas(self,):
        node_betas = get_beta_schedule("advance", self.num_timesteps, **{"scale_start": 0.9999, "scale_end": 0.0001, "width": 3})
        self.node_transition = GeneralCategoricalTransition(node_betas, self.init_lig_node_dim, "tomask", self.device)
        
        edge_betas = get_beta_schedule("segment", self.num_timesteps, 
                    **{"time_segment": [600, 400], "segment_diff": [{"scale_start": 0.9999, "scale_end": 0.001, "width": 3},
                                                                 {"scale_start": 0.001, "scale_end": 0.0001, "width": 2}]})
        self.edge_transition = GeneralCategoricalTransition(edge_betas, self.init_lig_edge_dim, "absorb", self.device)

        pos_betas = get_beta_schedule("advance", self.num_timesteps, **{"scale_start": 0.9999, "scale_end": 0.0001, "width": 3})
        self.pos_transition = ContigousTransition(pos_betas, 1., self.device)

    def forward(self, pock_n_batch, pock_node, pock_pos, lig_n_batch, lig_node, lig_edge, lig_e_batch, lig_edge_index, lig_pos_pert, lig_props, t):
       
        # 1. node, edge, time embedding
        time_embed_node = self.time_emb(t.index_select(0, lig_n_batch))
        time_embed_edge = self.time_emb(t.index_select(0, lig_e_batch))
        prop_embed = self.prop_lin(lig_props)
        lig_node_prop_embed = prop_embed[lig_n_batch]
        lig_edge_prop_embed = prop_embed[lig_e_batch]
        lig_node_pert = th.cat([self.lig_node_lin(lig_node), time_embed_node, lig_node_prop_embed], axis=-1)
        lig_edge_pert = th.cat([self.lig_edge_lin(lig_edge), time_embed_edge, lig_edge_prop_embed], axis=-1)

        pock_node = self.pock_node_lin(pock_node)
        pock_node = th.cat([pock_node, th.zeros(len(pock_node), 1).to(pock_node.device)], axis=-1)
        lig_node_pert = th.cat([lig_node_pert, th.ones(len(lig_node_pert), 1).to(lig_node_pert.device)], axis=-1)

        all_node, all_pos, all_batch, lig_mask = compose(pock_node, pock_pos, pock_n_batch, lig_node_pert, lig_pos_pert, lig_n_batch)
        sub_edge_index = knn_graph(all_pos, k=self.k, batch=all_batch)
        sub_edge_type, sub_edge_index = self._get_edge_type(sub_edge_index, lig_mask)
        sub_edge_batch = all_batch[sub_edge_index[0]]
        sub_edge = self.pock_edge_lin(sub_edge_type)
        node_batch_counts = th.bincount(all_batch)
        lig_node_batch_counts = th.bincount(lig_n_batch)
        cumulative_nodes = th.cat([th.tensor([0]).to(all_batch.device), th.cumsum(node_batch_counts, dim=0)[:-1]])
        cumulative_ligand_nodes = th.cat([th.tensor([0]).to(lig_n_batch.device), th.cumsum(lig_node_batch_counts, dim=0)[:-1]])
        new_lig_edge_index = lig_edge_index + cumulative_nodes[lig_e_batch] - cumulative_ligand_nodes[lig_e_batch]
        
        all_edge, all_edge_index, all_edge_batch, lig_edge_mask = edge_compose(
            sub_edge, sub_edge_index, sub_edge_batch, lig_edge_pert, new_lig_edge_index, lig_e_batch,
        )

        # 2. remove noise from noised ligand node and edge features
        out_lig_node, out_lig_edge, out_node_pos = self.denoiser(all_batch, all_node, all_pos, all_edge_batch, all_edge, all_edge_index, 
                    t.unsqueeze(-1)/self.num_timesteps, lig_edge_index, lig_mask, lig_edge_mask, lig_n_batch, lig_e_batch)

        return out_lig_node, out_lig_edge, out_node_pos
    
    def _get_edge_type(self, edge_index, lig_mask):
        src, dst = edge_index
        edge_type = th.zeros(len(src), dtype=th.int64).to(edge_index.device)
        n_src = lig_mask[src] == 1
        n_dst = lig_mask[dst] == 1
        edge_type[n_src & n_dst] = 0
        edge_type[n_src & ~n_dst] = 1
        edge_type[~n_src & n_dst] = 2
        edge_type[~n_src & ~n_dst] = 3

        nonzero_indices = th.nonzero(edge_type).ravel()
        edge_type = edge_type[nonzero_indices]
        edge_index = th.index_select(edge_index, dim=1, index=nonzero_indices)
        edge_type = F.one_hot(edge_type, num_classes=self.num_edge_types).to(th.float32)

        return edge_type, edge_index

    def get_loss(self, pock_batch, pock_node, pock_pos, lig_batch, 
                 lig_node, lig_halfedge, lig_e_halfbatch, lig_halfedge_index, lig_pos, lig_props, num_graphs, use_molgeo):
        dtype = lig_pos.dtype
        lig_pos, pock_pos, center = center_pock_lig_pos(lig_pos, pock_pos, lig_batch, pock_batch)

        # 1. sample noise levels
        time_step = self.sample_time(num_graphs=num_graphs, max_timestep=1000)

        # 2. perturb node, edge
        lig_pos_pert = self.pos_transition.add_noise(lig_pos, time_step, lig_batch)
        lig_pos_pert = lig_pos_pert.to(dtype)
        node_pert = self.node_transition.add_noise(lig_node, time_step, lig_batch)
        edge_pert = self.edge_transition.add_noise(lig_halfedge, time_step, lig_e_halfbatch)
        lig_edge_index = th.cat([lig_halfedge_index, lig_halfedge_index.flip(0)], axis=1)
        lig_e_batch = th.cat([lig_e_halfbatch, lig_e_halfbatch], axis=0)

        lig_node_pert, log_node_t, log_node_0 = node_pert
        lig_halfedge_pert, log_halfedge_t, log_halfedge_0 = edge_pert
        lig_edge_pert = th.cat([lig_halfedge_pert, lig_halfedge_pert], axis=0)

        # 3. denoise
        pred_lig_node, pred_lig_halfedge, pred_node_pos = self(pock_batch, pock_node, pock_pos, lig_batch,
                lig_node_pert, lig_edge_pert, lig_e_batch, lig_edge_index, lig_pos_pert, lig_props, time_step)

        # 4. loss
        # 4.1 pos loss
        pos_loss = nn.MSELoss()(pred_node_pos, lig_pos)

        # 4.2 atom type loss
        log_pred_node = F.log_softmax(pred_lig_node, dim=-1)
        log_node_real_post = self.node_transition.q_v_posterior(log_node_0, log_node_t, time_step, lig_batch)
        log_node_pred_post = self.node_transition.q_v_posterior(log_pred_node, log_node_t, time_step, lig_batch)
        kl_node_loss = self.node_transition.compute_v_Lt(log_node_real_post, log_node_pred_post, log_node_0, time_step, lig_batch)
        node_loss = th.mean(kl_node_loss) * 1000

        # 4.3 edge type loss
        log_pred_halfedge = F.log_softmax(pred_lig_halfedge, dim=-1)
        log_edge_real_post = self.edge_transition.q_v_posterior(log_halfedge_0, log_halfedge_t, time_step, lig_e_halfbatch)
        log_edge_pred_post = self.edge_transition.q_v_posterior(log_pred_halfedge, log_halfedge_t, time_step, lig_e_halfbatch)
        kl_edge_loss = self.edge_transition.compute_v_Lt(log_edge_real_post, log_edge_pred_post, log_halfedge_0, time_step, lig_e_halfbatch)
        edge_loss = th.mean(kl_edge_loss) * 10000

        # 4.4 geometric loss
        if use_molgeo:
            molgeo_loss = self.get_geo_loss(log_pred_node.detach(), log_pred_halfedge.detach(), pred_node_pos, lig_halfedge_index, lig_batch, lig_e_halfbatch)
        else:
            molgeo_loss = th.tensor(0)
    
        total_loss = node_loss + edge_loss + pos_loss + molgeo_loss * self.molgeo_weight

        loss_dict = {
            "loss": total_loss,
            "pos_loss": pos_loss,
            "geo_loss": molgeo_loss,
            "node_loss": node_loss,
            "edge_loss": edge_loss
        }

        pred_dict = {
            "pred_lig_node": F.softmax(pred_lig_node, dim=-1),
            "pred_lig_halfedge": F.softmax(pred_lig_halfedge, dim=-1),
            "pred_lig_pos": pred_node_pos
        }

        return loss_dict, pred_dict
    
    def get_geo_loss(self, log_pred_node, log_pred_halfedge, pred_pos, lig_halfedge_index, lig_n_batch, lig_e_halfbatch):
        mask_idx = self.init_lig_node_dim - 1
        pred_atom_idx = log_pred_node.argmax(dim=-1)
        valid_atom_mask = (pred_atom_idx != mask_idx)
        
        old_to_new = -th.ones_like(pred_atom_idx)
        old_to_new[valid_atom_mask] = th.arange(valid_atom_mask.sum(), device=pred_atom_idx.device, dtype=pred_atom_idx.dtype)

        pred_atom_idx = pred_atom_idx[valid_atom_mask]
        pred_pos = pred_pos[valid_atom_mask]
        lig_n_batch = lig_n_batch[valid_atom_mask]

        src = lig_halfedge_index[0]
        dst = lig_halfedge_index[1]
        valid_edge_mask = valid_atom_mask[src] & valid_atom_mask[dst]

        new_src = old_to_new[src[valid_edge_mask]]
        new_dst = old_to_new[dst[valid_edge_mask]]
        lig_halfedge_index = th.stack([new_src, new_dst], dim=0)

        pred_halfedge_idx = log_pred_halfedge.argmax(dim=-1)
        pred_halfedge_idx = pred_halfedge_idx[valid_edge_mask]
        lig_e_halfbatch = lig_e_halfbatch[valid_edge_mask]

        halfbond_mask = (pred_halfedge_idx != 0)

        pred_halfedge_idx = pred_halfedge_idx[halfbond_mask]
        halfbond_index = lig_halfedge_index[:, halfbond_mask]
        lig_e_halfbatch = lig_e_halfbatch[halfbond_mask]

        pred_atom_onehot = F.one_hot(pred_atom_idx, self.init_lig_node_dim-1).to(th.float32)
        pred_halfbond_onehot = F.one_hot(pred_halfedge_idx, self.init_lig_edge_dim).to(th.float32)
        
        halfbond_length = (pred_pos[halfbond_index[0]] - pred_pos[halfbond_index[1]]).norm(dim=-1)
        angle_atom_indices, angle_tensor, angle_halfedge_index, dihedral_atom_indices, dihedral_tensor, dihedral_halfedge_index = self.get_geo_info(
                            lig_n_batch, lig_e_halfbatch, halfbond_index, pred_halfedge_idx, pred_pos, self.remove_single_axis)
        
        bond_len_pi, bond_len_sigma, bond_len_mu, angle_pi, angle_sigma, angle_mu, dihedral_pi, dihedral_kappa, dihedral_mu = \
            self.mdn_model(pred_atom_onehot, pred_halfbond_onehot, halfbond_index, angle_halfedge_index, dihedral_halfedge_index)

        if len(halfbond_length) != 0:
            bond_len_loss = mdn_loss_fn(bond_len_pi, bond_len_sigma, bond_len_mu, halfbond_length).mean()
        else:
            bond_len_loss = th.tensor(0)
        if len(angle_tensor) != 0:
            angle_loss = mdn_loss_fn(angle_pi, angle_sigma, angle_mu, angle_tensor).mean()
        else:
            angle_loss = th.tensor(0)
        if len(dihedral_tensor) != 0:
            dihedral_loss = von_mises_mixture_loss(dihedral_pi, dihedral_kappa, dihedral_mu, dihedral_tensor).mean()
        else:
            dihedral_loss = th.tensor(0)

        return bond_len_loss + angle_loss + dihedral_loss
    
    def get_geo_info(self, lig_n_batch, lig_e_halfbatch, halfbond_index, halfbond_types, pos, remove_single_axis):
        
        all_angle_atom_indices = []
        all_angle_tensor_list = []
        all_angle_halfbond1_list = []
        all_angle_halfbond2_list = []

        all_dih_atom_indices = []
        all_dih_tensor_list = []
        all_dih_halfebond1_list = []
        all_dih_halfebond2_list = []
        all_dih_halfebond3_list = []
        
        unique_node_number = th.unique(lig_n_batch)
        atom_number_counts = 0
        bond_number_counts = 0
        for idx in unique_node_number:
            node_mask = (lig_n_batch == idx)
            halfbond_mask = (lig_e_halfbatch == idx)
            _pos = pos[node_mask]
          
            _halfbond_types = halfbond_types[halfbond_mask]
            _halfbond_index = halfbond_index.T[halfbond_mask] - atom_number_counts
            
            angle_atom_indices, angle_tensor, angle_halfbond_dict, dihedral_atom_indices, dihedral_tensor, dihedral_halfbond_dict = \
                self.get_case_angle_dihedral_info(_halfbond_index.T, _halfbond_types, _pos, remove_single_axis)
        
            all_angle_atom_indices.append(angle_atom_indices + atom_number_counts)
            all_angle_tensor_list.append(angle_tensor)
            all_angle_halfbond1_list.append(angle_halfbond_dict["bond_1"] + bond_number_counts)
            all_angle_halfbond2_list.append(angle_halfbond_dict["bond_2"] + bond_number_counts)

            all_dih_atom_indices.append(dihedral_atom_indices + atom_number_counts)
            all_dih_tensor_list.append(dihedral_tensor)
            all_dih_halfebond1_list.append(dihedral_halfbond_dict["bond_1"] + bond_number_counts)
            all_dih_halfebond2_list.append(dihedral_halfbond_dict["bond_2"] + bond_number_counts)
            all_dih_halfebond3_list.append(dihedral_halfbond_dict["bond_3"] + bond_number_counts)

            atom_number_counts += len(_pos)
            bond_number_counts += len(_halfbond_types)

        all_angle_atom_indices = th.cat(all_angle_atom_indices, axis=0)
        all_angle_tensor = th.cat(all_angle_tensor_list, axis=0)
        all_dih_atom_indices = th.cat(all_dih_atom_indices, axis=0)
        all_dih_tensor = th.cat(all_dih_tensor_list, axis=0)
        all_angle_halfbond1 = th.cat(all_angle_halfbond1_list, axis=0)
        all_angle_halfbond2 = th.cat(all_angle_halfbond2_list, axis=0)

        all_dih_halfebond1 = th.cat(all_dih_halfebond1_list, axis=0)
        all_dih_halfebond2 = th.cat(all_dih_halfebond2_list, axis=0)
        all_dih_halfebond3 = th.cat(all_dih_halfebond3_list, axis=0)

        all_angle_halfbond_index = th.cat([all_angle_halfbond1.reshape(-1, 1), all_angle_halfbond2.reshape(-1, 1)], axis=-1)
        all_dih_halfbond_index = th.cat([all_dih_halfebond1.reshape(-1, 1), all_dih_halfebond2.reshape(-1, 1),
                                         all_dih_halfebond3.reshape(-1, 1)], axis=-1)
        
        return all_angle_atom_indices, all_angle_tensor, all_angle_halfbond_index, all_dih_atom_indices, all_dih_tensor, all_dih_halfbond_index

    def get_case_angle_dihedral_info(self, halfbond_index, halfbond_types, pos, remove_single_axis):
    
        halfbond_number = len(halfbond_index[0])

        edge_index = th.cat([halfbond_index, halfbond_index.flip(0)], axis=-1)
        src, dst = edge_index

        halfedge_indicator = th.arange(halfbond_number).to(self.device)
        edge_indicator = th.cat([halfedge_indicator, halfedge_indicator], axis=0)
  
        angle_mask = (dst.unsqueeze(1) == src.unsqueeze(0))
        angle_mask &= (src.unsqueeze(1) != dst.unsqueeze(0))

        left_idx, right_idx = th.where(angle_mask)

        atom_1 = src[left_idx]
        atom_2 = dst[left_idx]
        atom_3 = dst[right_idx]
        atom_indices = th.cat([atom_1.reshape(-1, 1), atom_2.reshape(-1, 1), atom_3.reshape(-1, 1)], axis=-1)

        atom_mask = (atom_1 < atom_3)
        angle_atom_indices = atom_indices[atom_mask]

        bond_1 = edge_indicator[left_idx][atom_mask]
        bond_2 = edge_indicator[right_idx][atom_mask]

        angle_tensor = self._cal_batch_angle(pos[angle_atom_indices[:, 0]],
                                             pos[angle_atom_indices[:, 1]],
                                             pos[angle_atom_indices[:, 2]])
        
        # dihedral
        bond_types = th.cat([halfbond_types, halfbond_types], axis=-1)
        dih_two_hop_bond_idx = th.cat([edge_indicator[left_idx].reshape(-1, 1), edge_indicator[right_idx].reshape(-1, 1)], axis=-1)
      
        if remove_single_axis:
            _two_hop_mask = (bond_types[right_idx] != 1)
            mask_dih_two_hop_bond_idx = dih_two_hop_bond_idx[_two_hop_mask]
            two_hop_bond = atom_indices[_two_hop_mask]
        else:
            mask_dih_two_hop_bond_idx = dih_two_hop_bond_idx
            two_hop_bond = atom_indices

        if two_hop_bond.shape[0] > 10000: # limit the bond number to avoid GPU memory overflow
            two_hop_bond = two_hop_bond[:10000]
            mask_dih_two_hop_bond_idx = mask_dih_two_hop_bond_idx[:10000]

        a = two_hop_bond[:, 0]
        b = two_hop_bond[:, 1]
        c = two_hop_bond[:, 2]

        dih_mask = (src.unsqueeze(0) == c.unsqueeze(1))

        dih_mask &= (dst.unsqueeze(0) != a.unsqueeze(1))
        dih_mask &= (dst.unsqueeze(0) != b.unsqueeze(1))
        dih_mask &= (dst.unsqueeze(0) != c.unsqueeze(1))

        dih_left_idx, dih_right_idx = th.where(dih_mask)
        dih_atom_indices = th.stack([
                a[dih_left_idx],
                b[dih_left_idx],
                c[dih_left_idx],
                dst[dih_right_idx]
            ], dim=-1)

        dih_bond_1 = mask_dih_two_hop_bond_idx[dih_left_idx][:, 0]
        dih_bond_2 = mask_dih_two_hop_bond_idx[dih_left_idx][:, 1]
        dih_bond_3 = edge_indicator[dih_right_idx]

        dih_tensor = self._cal_batch_dihedral(pos[dih_atom_indices[:, 0]], 
                                        pos[dih_atom_indices[:, 1]], 
                                        pos[dih_atom_indices[:, 2]], 
                                        pos[dih_atom_indices[:, 3]])

        return angle_atom_indices, angle_tensor, {"bond_1": bond_1, "bond_2": bond_2}, dih_atom_indices, dih_tensor, \
            {"bond_1": dih_bond_1, "bond_2": dih_bond_2, "bond_3": dih_bond_3}

    def _cal_batch_angle(self, p1, p2, p3, eps=1e-6):
        """
        p1, p2, p3: [N, 3]
        return: [N] angle in degrees
        """
        vec1 = p1 - p2       # [N, 3]
        vec2 = p3 - p2       # [N, 3]

        dot = (vec1 * vec2).sum(dim=-1)
        norm1 = vec1.norm(dim=-1) + eps
        norm2 = vec2.norm(dim=-1) + eps  

        cos_theta = dot / (norm1 * norm2)
        cos_theta = cos_theta.clamp(-1.0 + eps, 1.0 - eps) 

        theta = th.acos(cos_theta)  

        return theta
    
    def _cal_batch_dihedral(self, p1, p2, p3, p4, eps=1e-6):
        """
        p1, p2, p3, p4: [N, 3]
        return: [N] dihedral angle in degrees
        """
        b0 = p2 - p1 
        b1 = p3 - p2
        b2 = p4 - p3

        n1 = th.cross(b0, b1, dim=-1)
        n2 = th.cross(b1, b2, dim=-1)

        b1_norm = b1.norm(dim=-1, keepdim=True).clamp_min(eps)
        u = b1 / b1_norm

        x = (n1 * n2).sum(dim=-1)
        y = (u * th.cross(n1, n2, dim=-1)).sum(dim=-1)

        angle = th.atan2(y, x) 
        return angle
            
    @th.no_grad() 
    def sample(self, n_graphs, pock_batch, pock_node, pock_pos,
                lig_batch, halfedge_index, halfedge_batch, lig_props):
        device = lig_batch.device
        lig_props = lig_props[None, :].repeat(n_graphs, 1)
        n_nodes_all = len(lig_batch)
        n_halfedges_all = len(halfedge_batch)

        # 1. get the init values of node and edge types
        node_init = self.node_transition.sample_init(n_nodes_all)
        halfedge_init = self.edge_transition.sample_init(n_halfedges_all)
        _, lig_node_h_init, log_node_type = node_init
        _, lig_halfedge_h_init, log_halfedge_type = halfedge_init
        node_types_number = lig_node_h_init.shape[-1]
        edge_types_number = lig_halfedge_h_init.shape[-1]
        lig_init_pos = th.randn(n_nodes_all, 3).to(th.float32).to(device)
        center = scatter(pock_pos, pock_batch, dim=0, reduce="mean")
        pock_pos = pock_pos - center[pock_batch]

        # 2. sample loop
        lig_node_h_pert = lig_node_h_init
        lig_pos_pert = lig_init_pos
        lig_halfedge_h_pert = lig_halfedge_h_init
        lig_edge_index = th.cat([halfedge_index, halfedge_index.flip(0)], axis=-1)
        lig_edge_batch = th.cat([halfedge_batch, halfedge_batch], axis=0)
        for i, step in tqdm(enumerate(range(self.num_timesteps)[::-1]), total=self.num_timesteps):
            time_step = th.full(size=(n_graphs, ), fill_value=step, dtype=th.long).to(device)
            lig_edge_h_pert = th.cat([lig_halfedge_h_pert, lig_halfedge_h_pert], axis=0)

            ## 2.1 inference
            pred_lig_node, pred_lig_halfedge, pred_lig_pos = self(pock_batch, pock_node, 
                    pock_pos, lig_batch, lig_node_h_pert, lig_edge_h_pert, lig_edge_batch, lig_edge_index, lig_pos_pert, lig_props, time_step)
           
            ## 2.2 get the t-1 state
            # pos
            lig_pos_prev = self.pos_transition.q_v_posterior(lig_pos_pert, pred_lig_pos, time_step, lig_batch)
            lig_pos_prev = lig_pos_prev.to(pred_lig_pos.dtype)

            # node types
            log_pred_node = F.log_softmax(pred_lig_node, dim=-1)
            log_node_type = self.node_transition.q_v_posterior(log_pred_node, log_node_type, time_step, lig_batch)
            lig_node_type_prev = log_sample_categorical(log_node_type)
            lig_node_h_prev = F.one_hot(lig_node_type_prev, node_types_number).float()

            # halfedge types
            log_pred_halfedge = F.log_softmax(pred_lig_halfedge, dim=-1)
            log_halfedge_type = self.edge_transition.q_v_posterior(log_pred_halfedge, log_halfedge_type, time_step, halfedge_batch)
            lig_halfedge_type_prev = log_sample_categorical(log_halfedge_type)
            lig_halfedge_h_prev = F.one_hot(lig_halfedge_type_prev, edge_types_number).float()

            ## 2.3
            lig_node_h_pert = lig_node_h_prev
            lig_pos_pert = lig_pos_prev
            lig_halfedge_h_pert = lig_halfedge_h_prev
        
        pred_lig_pos = pred_lig_pos + center[lig_batch]

        return {
            "pred": [pred_lig_node, pred_lig_pos, pred_lig_halfedge]
        }