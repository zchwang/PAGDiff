from torch.distributions import Normal
import torch as th
import numpy as np
import pandas as pd
import os

def von_mises_mixture_loss(pi, kappa, mu, theta, eps=1e-8):

    # reshape theta to [B, 1]
    theta = theta.unsqueeze(-1)
    log_pi = th.log(pi + eps)  # [B, K]

    # log C = -log(2π) - log(I0(kappa))
    # Use numerically stable log(I0(kappa))
    log_I0 = th.log(th.special.i0e(kappa) + eps) + kappa
    log_C = -th.log(th.tensor(2.0 * th.pi)) - log_I0  # [B, K]
    align = kappa * th.cos(theta - mu)  # [B, K]
    log_comp = log_pi + log_C + align  # [B, K]

    # mixture log-likelihood with logsumexp
    log_prob = th.logsumexp(log_comp, dim=-1)  # [B]

    # negative log likelihood
    nll = -log_prob.mean()
    return nll

def mdn_loss_fn(pi, sigma, mu, y, eps=1e-10):
    y = y.unsqueeze(-1)
    normal = Normal(mu, sigma)
    loglik = normal.log_prob(y.expand_as(normal.loc))
    loss = -th.logsumexp(th.log(pi + eps) + loglik, dim=1)
    return loss

def write_logfile(epoch, record_data, logfile):
    if epoch == 0:
        if os.path.exists(logfile):
            os.remove(logfile)

    index = [x for x in range(epoch + 1)]
    values = np.array(record_data).reshape(epoch+1, -1)
    columns = ["epoch", "T_len_loss", "T_angle_loss", "T_dihedral_loss", "T_loss",
               "V_len_loss", "V_angle_loss", "V_dihedral_loss", "V_loss"]
    df = pd.DataFrame(values, index=index, columns=columns)
    df.to_csv(logfile, float_format="%.5f")

def run_a_training_epoch(model, dataloader, optimizer, device):
    model.train()
    total_len_loss = 0
    total_angle_loss = 0
    total_dihedral_loss = 0
    total_loss = 0
    for step, data in enumerate(dataloader):
        keys, node_feats, pos, halfedge_index, halfedge_feats, angle_halfedge_index, angle, \
            dihedral_halfedge_index, dihedral = list(data.values())

        node_feats = node_feats.to(device)
        halfedge_index = halfedge_index.to(device)
        halfedge_feats = halfedge_feats.to(device)
        angle_halfedge_index = angle_halfedge_index.to(device)
        dihedral_halfedge_index = dihedral_halfedge_index.to(device)
        angle = angle.to(device)
        dihedral = dihedral.to(device)
        pos = pos.to(device)
        bond_len = (pos[halfedge_index[0]] - pos[halfedge_index[1]]).norm(dim=-1)

        bond_len_pi, bond_len_sigma, bond_len_mu, angle_pi, angle_sigma, angle_mu, dihedral_pi, dihedral_kappa, dihedral_mu = \
            model(node_feats, halfedge_feats, halfedge_index, angle_halfedge_index, dihedral_halfedge_index)
        
        bond_len_loss = mdn_loss_fn(bond_len_pi, bond_len_sigma, bond_len_mu, bond_len).mean()
        angle_loss = mdn_loss_fn(angle_pi, angle_sigma, angle_mu, angle).mean()
        dihedral_loss = von_mises_mixture_loss(dihedral_pi, dihedral_kappa, dihedral_mu, dihedral).mean()

        loss = bond_len_loss + angle_loss + dihedral_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_len_loss += bond_len_loss.cpu().detach().numpy()
        total_angle_loss += angle_loss.cpu().detach().numpy()
        total_dihedral_loss += dihedral_loss.cpu().detach().numpy()
        total_loss += loss.cpu().detach().numpy()

    N = len(dataloader)
    all_loss = np.array([total_len_loss, total_angle_loss, total_dihedral_loss, total_loss]) / N
    all_loss = np.round(all_loss, 5)

    return all_loss

def run_an_eval_epoch(model, dataloader, device):
    model.eval()

    with th.no_grad():
        total_len_loss = 0
        total_angle_loss = 0
        total_dihedral_loss = 0
        total_loss = 0
        for step, data in enumerate(dataloader):
            keys, node_feats, pos, halfedge_index, halfedge_feats, angle_halfedge_index, angle, \
            dihedral_halfedge_index, dihedral = list(data.values())

            node_feats = node_feats.to(device)
            halfedge_index = halfedge_index.to(device)
            halfedge_feats = halfedge_feats.to(device)
            angle = angle.to(device)
            dihedral = dihedral.to(device)
            pos = pos.to(device)
            bond_len = (pos[halfedge_index[0]] - pos[halfedge_index[1]]).norm(dim=-1)

            bond_len_pi, bond_len_sigma, bond_len_mu, angle_pi, angle_sigma, angle_mu, dihedral_pi, dihedral_kappa, dihedral_mu = \
                model(node_feats, halfedge_feats, halfedge_index, angle_halfedge_index, dihedral_halfedge_index)

            bond_len_loss = mdn_loss_fn(bond_len_pi, bond_len_sigma, bond_len_mu, bond_len).mean()
            angle_loss = mdn_loss_fn(angle_pi, angle_sigma, angle_mu, angle).mean()
            dihedral_loss = von_mises_mixture_loss(dihedral_pi, dihedral_kappa, dihedral_mu, dihedral).mean()

            loss = bond_len_loss + angle_loss + dihedral_loss

            total_len_loss += bond_len_loss.cpu().detach().numpy()
            total_angle_loss += angle_loss.cpu().detach().numpy()
            total_dihedral_loss += dihedral_loss.cpu().detach().numpy()
            total_loss += loss.cpu().detach().numpy()

        N = len(dataloader)
        all_loss = np.array([total_len_loss, total_angle_loss, total_dihedral_loss, total_loss]) / N
        all_loss = np.round(all_loss, 5)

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

        if self.count_epoch == self.patience:
            self.stop = True

        return self.is_bestmodel, self.stop
