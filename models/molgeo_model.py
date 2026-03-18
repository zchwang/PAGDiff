import os
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from models.graph_transformer import GraphTransformerModule

class LigandGeometricMDN(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_n_dim = config["in_n_dim"]
        in_e_dim = config["in_e_dim"]
        hid_n_dim = config["hid_n_dim"]
        hid_e_dim = config["hid_e_dim"]
        num_gaussians = config["num_gaussians"]
        layers = config["layers"]
        heads = config["heads"]

        self.n_encoder = nn.Sequential(nn.Linear(in_n_dim, hid_n_dim),
                                      nn.LayerNorm(hid_n_dim),
                                      nn.Linear(hid_n_dim, hid_n_dim))
        
        self.e_encoder = nn.Sequential(nn.Linear(in_e_dim, hid_e_dim),
                                      nn.LayerNorm(hid_e_dim),
                                      nn.Linear(hid_e_dim, hid_e_dim))
        
        self.gnn_layer = GraphTransformerModule(n_dim=hid_n_dim, 
                                                e_dim=hid_e_dim, 
                                                num_heads=heads, 
                                                drop_rate=0.0, 
                                                num_layers=layers)
        
        fusion_dim = hid_n_dim + hid_e_dim
        self.halfedge_norm = nn.LayerNorm(fusion_dim)
        self.length_lin = nn.Sequential(nn.Linear(hid_n_dim*2, hid_n_dim),
                                       nn.SiLU(),
                                       nn.Linear(hid_n_dim, hid_n_dim))

        self.angle_lin = nn.Sequential(nn.Linear(fusion_dim*2, fusion_dim),
                                       nn.SiLU(),
                                       nn.Linear(fusion_dim, fusion_dim))

        self.length_pi = nn.Linear(fusion_dim, num_gaussians)
        self.length_sigma = nn.Linear(fusion_dim, num_gaussians)
        self.length_mu = nn.Linear(fusion_dim, num_gaussians)

        self.angle_pi = nn.Linear(fusion_dim, num_gaussians)
        self.angle_sigma = nn.Linear(fusion_dim, num_gaussians)
        self.angle_mu = nn.Linear(fusion_dim, num_gaussians)

        self.dihedral_pi = nn.Linear(fusion_dim*3, num_gaussians)
        self.dihedral_kappa = nn.Linear(fusion_dim*3, num_gaussians)
        self.dihedral_mu = nn.Linear(fusion_dim*3, num_gaussians)

    def forward(self, node_feats, halfedge_feats, halfedge_index, angle_halfedge_index, dihedral_halfedge_index):
        
        edge_feats = th.cat([halfedge_feats, halfedge_feats], axis=0)
        edge_index = th.cat([halfedge_index, halfedge_index.flip(0)], axis=1)

        node_feats = self.n_encoder(node_feats)
        edge_feats = self.e_encoder(edge_feats)

        node_feats, edge_feats = self.gnn_layer(node_feats, edge_index, edge_feats)
    
        # bond length
        N_halfedge = len(halfedge_feats)
        halfedge_feats = edge_feats[:N_halfedge, :] + edge_feats[N_halfedge:, :]
        left_node_feats = node_feats[halfedge_index[0]]
        right_node_feats = node_feats[halfedge_index[1]]

        fusion_node_feats_1 = self.length_lin(th.cat([left_node_feats, right_node_feats], axis=-1))
        fusion_node_feats_2 = self.length_lin(th.cat([right_node_feats, left_node_feats], axis=-1))
        halfedge_feats = th.cat([halfedge_feats, fusion_node_feats_1 + fusion_node_feats_2], axis=-1)

        halfedge_feats = self.halfedge_norm(halfedge_feats)

        max_len_mu, min_len_mu = th.tensor(2.4), th.tensor(0.9)
        max_sigma, min_sigma = th.tensor(0.1), th.tensor(0.01)
        bond_len_pi = F.softmax(self.length_pi(halfedge_feats), -1)
        bond_len_mu = min_len_mu + (max_len_mu - min_len_mu) * th.sigmoid(self.length_mu(halfedge_feats))
        bond_len_sigma = min_sigma + (max_sigma - min_sigma) * th.sigmoid(self.length_sigma(halfedge_feats))

        # bond angle
        angle_bond1_index = angle_halfedge_index[:, 0]
        angle_bond2_index = angle_halfedge_index[:, 1]
        angle_bond1_emebd = halfedge_feats[angle_bond1_index]
        angle_bond2_emebd = halfedge_feats[angle_bond2_index]

        angle_fusion_embed_1 = self.angle_lin(th.cat([angle_bond1_emebd, angle_bond2_emebd], axis=-1))
        angle_fusion_embed_2 = self.angle_lin(th.cat([angle_bond2_emebd, angle_bond1_emebd], axis=-1))
        angle_embed = angle_fusion_embed_1 + angle_fusion_embed_2

        max_angle_mu, min_angle_mu = th.pi, th.tensor(1.0)
        max_angle_sigma, min_angle_sigma = th.tensor(0.5), th.tensor(0.01)
        angle_pi = F.softmax(self.angle_pi(angle_embed), -1)
        angle_mu = min_angle_mu + (max_angle_mu - min_angle_mu) * th.sigmoid(self.angle_mu(angle_embed))
        angle_sigma = min_angle_sigma + (max_angle_sigma - min_angle_sigma) * th.sigmoid(self.angle_sigma(angle_embed))

        # dihedral
        dihedral_bond1_index = dihedral_halfedge_index[:, 0]
        dihedral_bond2_index = dihedral_halfedge_index[:, 1]
        dihedral_bond3_index = dihedral_halfedge_index[:, 2]
        dihedral_embed = th.cat([halfedge_feats[dihedral_bond1_index], halfedge_feats[dihedral_bond2_index], 
                                 halfedge_feats[dihedral_bond3_index]], axis=-1)
        dihedral_pi = F.softmax(self.dihedral_pi(dihedral_embed), -1)
        max_dih_kappa, min_dih_kappa = th.tensor(30.), th.tensor(0.1)
        #dihedral_kappa = F.softplus(self.dihedral_kappa(dihedral_embed)) + 1e-4
        dihedral_kappa = min_dih_kappa + (max_dih_kappa - min_dih_kappa) * th.sigmoid(self.dihedral_kappa(dihedral_embed))
        dihedral_mu = F.tanh(self.dihedral_mu(dihedral_embed)) * th.pi

        return bond_len_pi, bond_len_sigma, bond_len_mu, angle_pi, angle_sigma, angle_mu, dihedral_pi, dihedral_kappa, dihedral_mu

