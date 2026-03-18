import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax
from torch_scatter import scatter

class GraphMultiHeadAttention(nn.Module):
    def __init__(self, n_in_dim, e_in_dim, n_out_dim, e_out_dim, num_heads):
        super().__init__()

        self.n_out_dim = n_out_dim 
        self.num_heads = num_heads
        self.hid_dim = n_out_dim * num_heads 

        self.q_lin = nn.Linear(n_in_dim, self.hid_dim, bias=False)
        self.k_lin = nn.Linear(n_in_dim, self.hid_dim, bias=False)
        self.v_lin = nn.Linear(n_in_dim, self.hid_dim, bias=False)
        
        self.e_lin = nn.Linear(e_in_dim, self.hid_dim, bias=False)

        self.out_node = nn.Linear(self.hid_dim, n_out_dim)
        self.out_edge = nn.Linear(self.hid_dim, e_out_dim)

    def forward(self, n_feat, edge_index, e_feat):
        N = n_feat.size(0)
        E = edge_index.size(1)

        Q = self.q_lin(n_feat).view(N, self.num_heads, self.n_out_dim)
        K = self.k_lin(n_feat).view(N, self.num_heads, self.n_out_dim)
        V = self.v_lin(n_feat).view(N, self.num_heads, self.n_out_dim)
        e_feat = self.e_lin(e_feat).view(E, self.num_heads, self.n_out_dim)

        left, right = edge_index

        product = Q[right] * K[left] / (self.n_out_dim ** 0.5)
        score = product * e_feat
        e_out = score.view(E, self.hid_dim)

        score = score.sum(dim=-1).clamp(-5, 5)
        weight = softmax(score, right, dim=0, num_nodes=N).unsqueeze(-1)

        n_out = scatter(weight * V[left], right, dim=0, dim_size=N, reduce="sum")
        n_out = n_out.view(N, self.hid_dim)

        n_out = self.out_node(n_out)
        e_out = self.out_edge(e_out)
        
        return n_out, e_out
    
class GraphTransformerLayer(nn.Module):
    def __init__(self, n_dim, e_dim, num_heads, drop_rate):
        super().__init__()
        self.n_dim = n_dim
        self.e_dim = e_dim 
        self.num_heads = num_heads
        self.dropout = nn.Dropout(p=drop_rate)

        self.attn = GraphMultiHeadAttention(
            n_in_dim=n_dim,
            e_in_dim=e_dim,
            n_out_dim=n_dim,
            e_out_dim=e_dim,
            num_heads=num_heads
        )

        self.n_norm1 = nn.LayerNorm(n_dim)
        self.e_norm1 = nn.LayerNorm(e_dim)

        self.node_lin = nn.Sequential(
            nn.Linear(n_dim, n_dim*2),
            nn.ReLU(),
            nn.Linear(n_dim*2, n_dim)
        )

        self.edge_lin = nn.Sequential(
            nn.Linear(e_dim, e_dim*2),
            nn.ReLU(),
            nn.Linear(e_dim*2, e_dim)
        )

        self.n_norm2 = nn.LayerNorm(n_dim)
        self.e_norm2 = nn.LayerNorm(e_dim)

    def forward(self, inp_n_feat, edge_index, inp_e_feat):

        n_attn_out, e_attn_out = self.attn(inp_n_feat, edge_index, inp_e_feat)
        n_feat = inp_n_feat + self.dropout(n_attn_out)
        e_feat = inp_e_feat + self.dropout(e_attn_out)

        n_feat = self.n_norm1(n_feat)
        e_feat = self.e_norm1(e_feat)

        inp_n_feat = n_feat
        inp_e_feat = e_feat 
        n_feat = self.node_lin(inp_n_feat)
        e_feat = self.edge_lin(inp_e_feat)
        
        n_feat = inp_n_feat + self.dropout(n_feat)
        e_feat = inp_e_feat + self.dropout(e_feat)

        n_feat = self.n_norm2(n_feat)
        e_feat = self.e_norm2(e_feat)

        return n_feat, e_feat

class GraphTransformerModule(nn.Module):
    def __init__(self, n_dim, e_dim, num_heads=2, drop_rate=0.2, num_layers=2):
        super().__init__()

        self.layers = nn.ModuleList([])
        for _ in range(num_layers):
            self.layers.append(
                GraphTransformerLayer(
                    n_dim=n_dim,
                    e_dim=e_dim,
                    num_heads=num_heads,
                    drop_rate=drop_rate
                )
            )
    
    def forward(self, n_feat, edge_index, e_feat):
        
        for layer in self.layers:
            n_feat, e_feat = layer(n_feat, edge_index, e_feat)

        return n_feat, e_feat