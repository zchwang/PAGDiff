import os
import torch as th
import torch.nn as nn
from torch_geometric.utils import softmax
from torch_scatter import scatter
import torch.nn.functional as F

class GraphMultiHeadAttention(nn.Module):
    def __init__(self, n_dim, e_dim, out_dim, heads=2, edge_bias=True):
        super().__init__()
        self.heads = heads
        self.edge_bias = edge_bias
        self.hid_dim = out_dim // heads
        self.scale = self.hid_dim ** -0.5

        self.lin_q = nn.Linear(n_dim+1, out_dim, bias=False)
        self.lin_k = nn.Linear(n_dim+1, out_dim, bias=False)
        self.lin_v = nn.Linear(n_dim+1, out_dim, bias=False)

        self.lin_e_k = nn.Linear(e_dim+1, out_dim, bias=False)
        self.lin_e_v = nn.Linear(e_dim+1, out_dim, bias=False)
        
        if self.edge_bias:
            self.lin_e_bias = nn.Linear(e_dim+1, heads, bias=False)
        
        self.out_lin = nn.Linear(out_dim, out_dim)

    def forward(self, n_feat, edge_index, e_feat, n_time, e_time):
        N = len(n_feat)
        
        left, right = edge_index
        n_feat = th.cat([n_feat, n_time], axis=-1)
        e_feat = th.cat([e_feat, e_time], axis=-1)

        Q = self.lin_q(n_feat).view(-1, self.heads, self.hid_dim)
        K = self.lin_k(n_feat).view(-1, self.heads, self.hid_dim)
        V = self.lin_v(n_feat).view(-1, self.heads, self.hid_dim)

        dK = self.lin_e_k(e_feat).view(-1, self.heads, self.hid_dim)
        dV = self.lin_e_v(e_feat).view(-1, self.heads, self.hid_dim)

        new_K = K[right] + dK 
        new_V = V[right] + dV

        scores = (Q[left] * new_K).sum(dim=-1) * self.scale
        if self.edge_bias:
            scores = scores + self.lin_e_bias(e_feat)

        alpha = softmax(scores, left, num_nodes=N) # [E, heads]
        msg = alpha.unsqueeze(-1) * new_V
        _out = th.zeros(N, self.heads, self.hid_dim, device=n_feat.device)
        out = scatter(msg, left, dim=0, out=_out, reduce="sum")
        out = out.reshape(N, self.heads * self.hid_dim)
        out = self.out_lin(out)

        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.heads = heads 
        self.head_dim = embed_dim // heads 

        self.q_lin = nn.Linear(embed_dim, embed_dim)
        self.k_lin = nn.Linear(embed_dim, embed_dim)
        self.v_lin = nn.Linear(embed_dim, embed_dim)

        self.out_lin = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, q, k, v, q_mask=None, k_mask=None):
        B, seq_len, _ = q.size()

        q = self.q_lin(q)
        k = self.k_lin(k)
        v = self.v_lin(v)

        q = q.view(B, -1, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, -1, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, -1, self.heads, self.head_dim).transpose(1, 2)

        scores = th.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, H, L, L]

        if q_mask is not None:
            q_mask_exp = q_mask[:, None, :, None]
            scores = scores.masked_fill(q_mask_exp == 0, -1e-9)
        
        if k_mask is not None:
            k_mask_exp = k_mask[:, None, None, :]
            scores = scores.masked_fill(k_mask_exp == 0, 1e-9)
        
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = th.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.embed_dim)
        out = self.out_lin(out)

        return out, attn
    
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

class EdgeUpdate(nn.Module):
    def __init__(self, n_in_dim, e_in_dim, e_out_dim):
        super().__init__()
        self.edge_left_lin = BondFFN(n_in_dim, e_in_dim, e_in_dim*2, e_in_dim)
        self.edge_right_lin = BondFFN(n_in_dim, e_in_dim, e_in_dim*2, e_in_dim)
        self.node_left_lin = nn.Linear(n_in_dim, e_in_dim)
        self.node_right_lin = nn.Linear(n_in_dim, e_in_dim)
        self.edge_lin = nn.Linear(e_in_dim, e_in_dim)
        self.norm = nn.LayerNorm(e_out_dim)
        
        self.out = nn.Linear(e_in_dim, e_in_dim)

    def forward(self, in_n_feats, in_e_feats, u, v, e_time):
        msg_left = self.edge_left_lin(in_e_feats, in_n_feats[u], e_time)
        msg_left = scatter(msg_left, v, dim=0, reduce="sum")
        msg_left = msg_left[u]

        msg_right = self.edge_right_lin(in_e_feats, in_n_feats[v], e_time)
        msg_right = scatter(msg_right, u, dim=0, reduce="sum")
        msg_right = msg_right[v]

        e_feats = msg_left + msg_right + self.node_left_lin(in_n_feats[u]) + self.node_right_lin(in_n_feats[v]) + self.edge_lin(in_e_feats)
        e_feats = self.norm(e_feats)
        e_feats = self.out(F.silu(e_feats))
       
        return e_feats

class NodeUpdate(nn.Module):
    def __init__(self, n_in_dim, e_in_dim, hid_dim):
        super().__init__()
        self.node_lin = nn.Sequential(nn.Linear(n_in_dim, hid_dim),
                                      nn.LayerNorm(hid_dim),
                                      nn.Linear(hid_dim, hid_dim))
        self.edge_lin = nn.Sequential(nn.Linear(e_in_dim, hid_dim),
                                      nn.LayerNorm(hid_dim),
                                      nn.Linear(hid_dim, hid_dim))
        self.msg_lin = nn.Linear(hid_dim, hid_dim)

        self.gate = nn.Sequential(nn.Linear(n_in_dim+e_in_dim+1, hid_dim),
                                  nn.LayerNorm(hid_dim, hid_dim),
                                  nn.Linear(hid_dim, hid_dim))
        
        self.residual_lin = nn.Linear(hid_dim, hid_dim)
        self.norm = nn.LayerNorm(hid_dim)
        self.out = nn.Linear(hid_dim, n_in_dim)

    def forward(self, in_n_feats, in_e_feats, u, v, n_time):
        e_feats = self.edge_lin(in_e_feats)
        node_feats = self.node_lin(in_n_feats)
        
        msg = self.msg_lin(e_feats * node_feats[u])
        gate = self.gate(th.cat([in_e_feats, node_feats[u], n_time[u]], axis=-1))
        msg = msg * th.sigmoid(gate)

        aggr_msg = scatter(msg, v, dim=0, reduce="sum")
        out = self.residual_lin(in_n_feats) + aggr_msg

        out = self.out(F.silu(self.norm(out)))

        return out

class GraphNeuralNetwork(nn.Module):
    def __init__(self, n_in_dim, e_in_dim, n_hid_dim, e_hid_dim, layers=3):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(n_in_dim, n_hid_dim), 
            nn.LayerNorm(n_hid_dim), 
            nn.SiLU()
        )
        
        self.edge_encoder = nn.Sequential(
            nn.Linear(e_in_dim, e_hid_dim), 
            nn.LayerNorm(e_hid_dim), 
            nn.SiLU()
        )
        
        self.update_node_list = nn.ModuleList([
            NodeUpdate(n_hid_dim, e_hid_dim, n_hid_dim)
            for _ in range(layers)
        ])
        
        self.update_edge_list = nn.ModuleList([
            EdgeUpdate(n_hid_dim, e_hid_dim, e_hid_dim)
            for _ in range(layers)
        ])

    def forward(self, node_feats, edge_index, edge_feats, n_time, e_time):
        node_feats = self.node_encoder(node_feats)
        edge_feats = self.edge_encoder(edge_feats)

        u, v = edge_index
        for n_layer, e_layer in zip(self.update_node_list, self.update_edge_list):
            edge_feats = e_layer(node_feats, edge_feats, u, v, e_time)
            node_feats = n_layer(node_feats, edge_feats, u, v, n_time)
            
        return node_feats, edge_feats
 

class GatedMLP(nn.Module):
    def __init__(self, e_dim, n_dim, hid_dim):
        super().__init__()
        self.e_lin = nn.Linear(e_dim, hid_dim)
        self.n_lin = nn.Linear(n_dim, hid_dim)
        self.inter_lin = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, hid_dim)
        )
        self.g_lin = nn.Linear(e_dim+n_dim+1, hid_dim)

    def forward(self, inp_e_feats, inp_n_feats, edge_time):
        e_feats = self.e_lin(inp_e_feats)
        n_feats = self.n_lin(inp_n_feats)
        feats = self.inter_lin(e_feats * n_feats)
        g = self.g_lin(th.cat([inp_e_feats, inp_n_feats, edge_time], axis=-1))
        feats = feats * th.sigmoid(g)

        return feats

class EdgeBlock(nn.Module):
    def __init__(self, in_n_dim, in_e_dim, hid_dim):
        super().__init__()
        self.u_gmlp = GatedMLP(in_e_dim, in_n_dim, hid_dim)
        self.v_gmlp = GatedMLP(in_e_dim, in_n_dim, hid_dim)
        self.u_lin = nn.Linear(in_n_dim, hid_dim)
        self.v_lin = nn.Linear(in_n_dim, hid_dim)
        self.edge_lin = nn.Linear(in_e_dim, hid_dim)
        self.norm = nn.LayerNorm(hid_dim)
        self.edge_out_lin = nn.Linear(hid_dim, in_e_dim)

    def forward(self, e_feats, edge_index, n_feats, edge_time):
        u, v = edge_index
        u_feats = n_feats[u]
        v_feats = n_feats[v]

        u_feats = self.u_gmlp(e_feats, u_feats, edge_time) # [N_edge, hid_dim]
        v_feats = self.v_gmlp(e_feats, v_feats, edge_time)

        node_u_to_v_feats = scatter(u_feats, v, dim=0, reduce="sum")
        node_v_to_u_feats = scatter(v_feats, u, dim=0, reduce="sum")

        edge_feats = node_u_to_v_feats[u] + node_v_to_u_feats[v] + self.u_lin(n_feats[u]) + self.v_lin(n_feats[v]) + self.edge_lin(e_feats)
        edge_feats = F.relu(self.norm(edge_feats))
        edge_feats = self.edge_out_lin(edge_feats)

        return edge_feats

