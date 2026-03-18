import numpy as np
import torch as th
import pandas as pd
import os

def write_logfile(epoch, record_data, logfile):
    if epoch == 0:
        if os.path.exists(logfile):
            os.remove(logfile)

    index = [x for x in range(epoch + 1)]
    values = np.array(record_data).reshape(epoch+1, -1)
    columns = ["epoch", "T_node_loss", "T_edge_loss", "T_pos_loss", "T_geo_loss", "T_loss", 
               "V_node_loss", "V_edge_loss", "V_pos_loss", "V_geo_loss", "V_loss"]
    df = pd.DataFrame(values, index=index, columns=columns)
    df.to_csv(logfile, float_format="%.5f")

def run_epoch_training(epoch, model, dataloader, optimizer, device):
    model.train()

    total_loss = 0
    total_edge_loss = 0
    total_node_loss = 0
    total_pos_loss = 0
    total_geo_loss = 0
    total_n_graphs = 0
    for step, data in enumerate(dataloader): 
        keys = data["keys"]
        n_graphs = len(keys)
       
        pock_batch = data["pock_batch"].to(device)
        pock_nfeats = data["pock_atom_feats"].to(device)
        pock_pos = data["pock_atom_xyz"].to(device)
        lig_batch = data["lig_batch"].to(device)
        lig_nfeats = data["lig_nfeats"].to(device)
        lig_halfedge_batch = data["lig_e_batch"].to(device)
        lig_halfedge_index = data["lig_e_index"].to(device)
        lig_halfedge_feats = data["lig_efeats"].to(device)
        lig_pos = data["lig_pos"].to(device)
        lig_props = data["lig_props"].to(device)
        
        if epoch >= 2:
            use_molgeo = True
        else:
            use_molgeo = False
        
        loss_dict, pred_dict = model.get_loss(pock_batch, pock_nfeats, pock_pos,
                     lig_batch, lig_nfeats, lig_halfedge_feats, lig_halfedge_batch, lig_halfedge_index, lig_pos, lig_props, n_graphs, use_molgeo)
        
        node_loss = loss_dict["node_loss"]
        edge_loss = loss_dict["edge_loss"]
        pos_loss = loss_dict["pos_loss"]
        geo_loss = loss_dict["geo_loss"]
        loss = loss_dict["loss"]
        optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5, norm_type=2)
        optimizer.step()
        total_node_loss += node_loss.cpu().detach().numpy() * n_graphs
        total_edge_loss += edge_loss.cpu().detach().numpy() * n_graphs
        total_pos_loss += pos_loss.cpu().detach().numpy() * n_graphs
        total_geo_loss += geo_loss.cpu().detach().numpy() * n_graphs
        total_loss += loss.cpu().detach().numpy() * n_graphs
        total_n_graphs += n_graphs
    
    N = len(dataloader)
    all_loss = np.round(np.array([total_node_loss/total_n_graphs, total_edge_loss/total_n_graphs, total_pos_loss/total_n_graphs, 
                                  total_geo_loss/total_n_graphs, total_loss/total_n_graphs]), 5)

    return all_loss


def run_epoch_eval(epoch, model, dataloader, device, return_pred=False):
    model.eval()
    with th.no_grad():
        total_loss = 0
        total_edge_loss = 0
        total_node_loss = 0
        total_pos_loss = 0
        total_geo_loss = 0
        total_n_graphs = 0
        pred_node_list = []
        pred_edge_list = []
        pred_pos_list = []
        lig_halfedge_list = []

        for step, data in enumerate(dataloader):
            keys = data["keys"]
            n_graphs = len(keys)
            pock_batch = data["pock_batch"].to(device)
            pock_nfeats = data["pock_atom_feats"].to(device)
            pock_pos = data["pock_atom_xyz"].to(device)
            lig_batch = data["lig_batch"].to(device)
            lig_nfeats = data["lig_nfeats"].to(device)
            lig_halfedge_batch = data["lig_e_batch"].to(device)
            lig_halfedge_index = data["lig_e_index"].to(device)
            lig_halfedge_feats = data["lig_efeats"].to(device)
            lig_pos = data["lig_pos"].to(device)
            lig_props = data["lig_props"].to(device)
            
            if epoch >= 2:
                use_molgeo = True
            else:
                use_molgeo = False

            loss_dict, pred_dict = model.get_loss(pock_batch, pock_nfeats, pock_pos,
                     lig_batch, lig_nfeats, lig_halfedge_feats, lig_halfedge_batch, lig_halfedge_index, lig_pos, lig_props, n_graphs, use_molgeo)
            node_loss = loss_dict["node_loss"]
            edge_loss = loss_dict["edge_loss"]
            pos_loss = loss_dict["pos_loss"]
            geo_loss = loss_dict["geo_loss"]
            loss = loss_dict["loss"]
            total_node_loss += node_loss.cpu().detach().numpy() * n_graphs
            total_edge_loss += edge_loss.cpu().detach().numpy() * n_graphs
            total_pos_loss += pos_loss.cpu().detach().numpy() * n_graphs
            total_geo_loss += geo_loss.cpu().detach().numpy() * n_graphs
            total_loss += loss.cpu().detach().numpy() * n_graphs
            total_n_graphs += n_graphs

            if return_pred:
                pred_lig_node = pred_dict["pred_lig_node"].cpu().detach().numpy()
                pred_lig_halfedge = pred_dict["pred_lig_halfedge"].cpu().detach().numpy()
                pred_pos = pred_dict["pred_lig_pos"].cpu().detach().numpy()
                lig_halfedge_index = lig_halfedge_index.cpu().detach().numpy()
                lig_batch = lig_batch.cpu().detach().numpy()
                lig_halfedge_batch = lig_halfedge_batch.cpu().detach().numpy()

                for b in lig_batch.unique():
                    nodes = pred_lig_node[lig_batch==b]
                    pred_node_list.append(nodes)
                    pos = pred_pos[lig_batch==b]
                    pred_pos_list.append(pos)

                count_edges = 0
                for b in lig_halfedge_batch.unique():
                    edges = pred_lig_halfedge[lig_halfedge_batch==b]
                    edge_index = lig_halfedge_index[lig_halfedge_batch == b]
                    edge_index = edge_index - count_edges
                    count_edges += len(edges)
                    pred_edge_list.append(edges)
                    lig_halfedge_list.append(edge_index)
                
        N = len(dataloader)
        all_loss = np.round(np.array([total_node_loss/total_n_graphs, total_edge_loss/total_n_graphs, total_pos_loss/total_n_graphs, 
                                      total_geo_loss/total_n_graphs, total_loss/total_n_graphs]), 5)

        if return_pred:
            return all_loss, pred_node_list, pred_edge_list, pred_pos_list, lig_halfedge_list
        else:
            return all_loss
        
class EarlyStopping(object):
    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.min_loss = 99.
        self.count_epoch = 0
        self.stop = False
        self.is_bestmodel = False

    def check(self, epoch, cur_loss):
        if epoch == 0:
            self.min_loss = cur_loss
            self.count_epoch += 1
            self.is_bestmodel = True
        else:
            if cur_loss < self.min_loss - self.min_delta:
                self.min_loss = cur_loss
                self.count_epoch = 0
                self.is_bestmodel = True
            else:
                self.count_epoch += 1
                self.is_bestmodel = False

        if epoch < 80:
            self.count_epoch = 0

        if self.count_epoch == self.patience:
            self.stop = True

        return self.is_bestmodel, self.stop


