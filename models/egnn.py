import torch.nn as nn
import torch as th
from torch_scatter import scatter
import torch.nn.functional as F
from models.diffusion import GaussianSmearing

class BondFFN(nn.Module):
    def __init__(self, n_hid_dim, e_hid_dim, inter_dim, out_dim):
        super().__init__()
        self.edge_lin = nn.Linear(e_hid_dim, inter_dim)
        self.node_lin = nn.Linear(n_hid_dim, inter_dim)
        self.inter_lin = nn.Sequential(nn.Linear(inter_dim, inter_dim),
                                       nn.LayerNorm(inter_dim),
                                       nn.Linear(inter_dim, out_dim))
        self.gate = nn.Sequential(nn.Linear(n_hid_dim+e_hid_dim+1, inter_dim),
                                  nn.LayerNorm(inter_dim),
                                  nn.Linear(inter_dim, out_dim))

    def forward(self, in_edge_feats, in_node_feats, time):
        edge_feats = self.edge_lin(in_edge_feats)
        node_feats = self.node_lin(in_node_feats)
        inter_feats = edge_feats * node_feats
        inter_feats = self.inter_lin(inter_feats)
        gate = self.gate(th.cat([in_edge_feats, in_node_feats, time], axis=-1))
        inter_feats = inter_feats * th.sigmoid(gate)

        return inter_feats

class NodeBlock(nn.Module):
    def __init__(self, n_dim, e_dim, hid_dim):
        super().__init__()
        self.node_lin = nn.Sequential(nn.Linear(n_dim, hid_dim),
                                      nn.LayerNorm(hid_dim),
                                      nn.Linear(hid_dim, hid_dim))
        self.edge_lin = nn.Sequential(nn.Linear(e_dim, hid_dim),
                                      nn.LayerNorm(hid_dim),
                                      nn.Linear(hid_dim, hid_dim))
        self.gate = nn.Sequential(nn.Linear(n_dim+e_dim+1, hid_dim),
                                  nn.LayerNorm(hid_dim),
                                  nn.Linear(hid_dim, hid_dim))
        self.msg_lin = nn.Linear(hid_dim, hid_dim)
        self.residual_lin = nn.Linear(hid_dim, hid_dim)
        self.norm = nn.LayerNorm(hid_dim)
        self.out_lin = nn.Linear(hid_dim, n_dim)

    def forward(self, inp_n_feat, edge_index, inp_e_feat, n_time):
        left, right = edge_index
        n_feat = self.node_lin(inp_n_feat)
        e_feat = self.edge_lin(inp_e_feat)

        msg = self.msg_lin(e_feat * n_feat[left])
        gate = self.gate(th.cat([inp_e_feat, inp_n_feat[left], n_time[left]], axis=-1))
        msg = msg * th.sigmoid(gate)

        aggr_msg = scatter(msg, right, dim=0, reduce="sum")
        out = self.residual_lin(inp_n_feat) + aggr_msg

        out = self.norm(out)
        out = self.out_lin(F.silu(out))

        return out

class EdgeBlock(nn.Module):
    def __init__(self, e_dim, n_dim, hid_dim):
        super().__init__()
        self.edge_left_lin = BondFFN(n_dim, e_dim, hid_dim, e_dim)
        self.edge_right_lin = BondFFN(n_dim, e_dim, hid_dim, e_dim)

        self.node_left_lin = nn.Linear(n_dim, e_dim)
        self.node_right_lin = nn.Linear(n_dim, e_dim)
        self.edge_lin = nn.Linear(e_dim, e_dim)
        self.norm = nn.LayerNorm(e_dim)
        self.out_lin = nn.Linear(e_dim, e_dim)

    def forward(self, inp_e_feat, edge_index, inp_n_feat, e_time):
        N = inp_n_feat.shape[0]

        left, right = edge_index
        msg_left = self.edge_left_lin(inp_e_feat, inp_n_feat[left], e_time)
        msg_left = scatter(msg_left, right, dim=0, dim_size=N)
        msg_left = msg_left[left]

        msg_right = self.edge_right_lin(inp_e_feat, inp_n_feat[right], e_time)
        msg_right = scatter(msg_right, left, dim=0, dim_size=N)
        msg_right = msg_right[right]

        edge_feat = (msg_left + msg_right + self.node_left_lin(inp_n_feat[left]) 
                     + self.node_right_lin(inp_n_feat[right]) 
                     + self.edge_lin(inp_e_feat))
        edge_feat = self.out_lin(F.silu(self.norm(edge_feat)))

        return edge_feat

class PosBlock(nn.Module):
    def __init__(self, n_dim, e_dim, hid_dim):
        super().__init__()
        self.left_lin = nn.Sequential(nn.Linear(n_dim, hid_dim),
                                      nn.LayerNorm(hid_dim),
                                      nn.Linear(hid_dim, e_dim))
        self.right_lin = nn.Sequential(nn.Linear(n_dim, hid_dim),
                                      nn.LayerNorm(hid_dim),
                                      nn.Linear(hid_dim, e_dim))
        self.edge_lin = BondFFN(e_dim, e_dim, n_dim, 1)
    
    def forward(self, n_feat, e_feat, edge_index, relative_vec, dist, e_time):
        left, right = edge_index
        
        msg_left = self.left_lin(n_feat[left])
        msg_right = self.right_lin(n_feat[right])
        weight = self.edge_lin(e_feat, msg_left*msg_right, e_time)
      
        force = weight * relative_vec / (dist.unsqueeze(-1) + 1.) / (dist.unsqueeze(-1) + 1.)
        delta_pos = scatter(force, right, dim=0, reduce="sum", dim_size=n_feat.shape[0])

        return delta_pos
    
class PocketLigandNetwork(nn.Module):
    def __init__(self, init_n_dim, init_e_dim, n_dim, e_dim, cutoff=15, num_blocks=3, num_gaussians=16):
        super().__init__()

        self.n_atom_types = init_n_dim
        self.n_edge_types = init_e_dim
        self.num_blocks = num_blocks
        self.dist_embed = GaussianSmearing(start=0, stop=cutoff, num_gaussians=num_gaussians)
        self.update_node_list = nn.ModuleList([])
        self.update_edge_list = nn.ModuleList([])
        self.update_pos_list = nn.ModuleList([])
        self.edge_lin_list = nn.ModuleList([])
        for _ in range(num_blocks):
            self.update_node_list.append(NodeBlock(n_dim, e_dim, n_dim))
            self.update_edge_list.append(EdgeBlock(e_dim, n_dim, e_dim))
            self.update_pos_list.append(PosBlock(n_dim, e_dim, e_dim))
            self.edge_lin_list.append(nn.Linear(e_dim+num_gaussians, e_dim))
        
        #self.lig_gnn_list = nn.ModuleList([])
        #self.lig_node_lin_list = nn.ModuleList([])
        #self.lig_gate_list = nn.ModuleList([])
        #for _ in range(int(num_blocks/2)):
        #    self.lig_gnn_list.append(
        #        GraphTransformerModule(n_dim, e_dim, num_heads=2, drop_rate=0.2, num_layers=2, have_time=True)
        #    )
        #    self.lig_node_lin_list.append(nn.Sequential(nn.Linear(n_dim*2, n_dim), nn.SiLU()))
        #    self.lig_gate_list.append(nn.Linear(n_dim, n_dim))
            
        self.node_decoder = nn.Sequential(nn.Linear(n_dim, n_dim), nn.Linear(n_dim, init_n_dim), nn.LayerNorm(init_n_dim), nn.ELU())
        self.edge_decoder = nn.Sequential(nn.Linear(e_dim, e_dim), nn.Linear(e_dim, init_e_dim), nn.LayerNorm(init_e_dim), nn.ELU())

    def forward(self, all_batch, all_node, all_pos, all_edge_batch, all_edge, edge_index, time, init_lig_edge_index, lig_mask, lig_edge_mask, lig_n_batch, lig_e_batch):
        num_lig_halfedge = int(len(lig_e_batch)/2)
        num_half = int(self.num_blocks/2)
        for num in range(self.num_blocks):
            #if num >= num_half:
            #    lig_intra_node, lig_intra_edge = self.lig_gnn_list[num-num_half](all_node[lig_mask], init_lig_edge_index, all_edge[lig_edge_mask], time[lig_n_batch], time[lig_e_batch])
            #    lig_global_feats = scatter(lig_intra_node, lig_n_batch, dim=0, reduce="mean")
            #    lig_global_feats = lig_global_feats[lig_n_batch]
            #    fused_lig_feats = self.lig_node_lin_list[num-num_half](th.cat([all_node[lig_mask], lig_global_feats], axis=-1))
            #    gate = th.sigmoid(self.lig_gate_list[num-num_half](fused_lig_feats))
            #    all_node[lig_mask] += gate * fused_lig_feats

            edge_dist_embed, relative_vec, dist = self._build_edges_dist(all_pos, edge_index)
       
            all_edge = th.cat([all_edge, edge_dist_embed], axis=-1)
            all_edge = self.edge_lin_list[num](all_edge)
            node_msg = self.update_node_list[num](all_node, edge_index, all_edge, time[all_batch])
            all_edge = all_edge + self.update_edge_list[num](all_edge, edge_index, all_node, time[all_edge_batch])
            all_node = all_node + node_msg
            delta_pos = self.update_pos_list[num](all_node, all_edge, edge_index, relative_vec, dist, time[all_edge_batch])
            all_pos = all_pos + delta_pos * lig_mask[:, None]
       
        pred_lig_node = self.node_decoder(all_node[lig_mask])        
        pred_lig_halfedge = self.edge_decoder(all_edge[lig_edge_mask][:num_lig_halfedge] + all_edge[lig_edge_mask][num_lig_halfedge:])

        return pred_lig_node, pred_lig_halfedge, all_pos[lig_mask]

    def _build_edges_dist(self, pos, edge_index):
        # distance
        relative_vec = pos[edge_index[1]] - pos[edge_index[0]]
        distance = th.norm(relative_vec, dim=-1, p=2)
        edge_dist = self.dist_embed(distance)
        return edge_dist, relative_vec, distance

