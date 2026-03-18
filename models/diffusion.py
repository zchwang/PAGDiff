import torch as th
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from models.diff_utils import index_to_log_onehot, log_sample_categorical, extract, categorical_kl, log_categorical
from torch_scatter import scatter 

def sigmoid(x):
    return 1 / (np.exp(-x) + 1)

def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 0, 0.999)

def advance_schedule(timesteps, scale_start, scale_end, width):
    k = width
    A0 = scale_end
    A1 = scale_start

    a = (A0-A1)/(sigmoid(-k) - sigmoid(k))
    b = 0.5 * (A0 + A1 - a)

    x = np.linspace(-1, 1, timesteps)
    y = a * sigmoid(- k * x) + b
    
    alphas_cumprod = y 
    alphas = np.zeros_like(alphas_cumprod)
    alphas[0] = alphas_cumprod[0]
    alphas[1:] = alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = 1 - alphas
    betas = np.clip(betas, 0, 1)
    
    return betas, alphas_cumprod

def segment_schedule(timesteps, time_segment, segment_diff):
    assert np.sum(time_segment) == timesteps
    alphas_cumprod = []
    for i in range(len(time_segment)):
        time_this = time_segment[i] + 1
        params = segment_diff[i]
        _, alpha_this = advance_schedule(time_this, **params)
        alphas_cumprod.extend(alpha_this[1:])
    alphas_cumprod = np.array(alphas_cumprod)

    alphas = np.zeros_like(alphas_cumprod)
    alphas[0] = alphas_cumprod[0]
    alphas[1:] = alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = 1 - alphas
    betas = np.clip(betas, 0, 1)
    return betas

def compose(pock_node, pock_pos, pock_batch, lig_node, lig_pos, lig_batch):
    all_batch = th.cat([lig_batch, pock_batch], axis=0)
    sort_idx = th.sort(all_batch, stable=True).indices
    all_batch = all_batch[sort_idx]

    lig_mask = th.cat([
        th.ones(lig_batch.size(0), device=lig_batch.device).bool(),
        th.zeros(pock_batch.size(0), device=pock_batch.device).bool()
    ], dim=0)[sort_idx]

    all_node = th.cat([lig_node, pock_node], axis=0)[sort_idx]
    all_pos = th.cat([lig_pos, pock_pos], axis=0)[sort_idx]

    return all_node, all_pos, all_batch, lig_mask

def edge_compose(sub_edge, sub_edge_index, sub_edge_batch, lig_edge, lig_edge_index, lig_edge_batch):
    all_batch = th.cat([lig_edge_batch, sub_edge_batch], axis=0)
    lig_edge_mask = th.cat([th.ones(lig_edge_batch.size(0), device=lig_edge_batch.device).bool(),
                            th.zeros(sub_edge_batch.size(0), device=sub_edge_batch.device).bool()], axis=0)
    all_edge = th.cat([lig_edge, sub_edge], axis=0)
    all_edge_index = th.cat([lig_edge_index, sub_edge_index], axis=-1)

    return all_edge, all_edge_index, all_batch, lig_edge_mask 

class GaussianSmearing(nn.Module):
    def __init__(self, start=0.0, stop=10.0, num_gaussians=50, type_='exp'):
        super().__init__()
        self.start = start
        self.stop = stop
        if type_ == 'exp':
            offset = th.exp(th.linspace(start=np.log(start+1), end=np.log(stop+1), steps=num_gaussians)) - 1
        elif type_ == 'linear':
            offset = th.linspace(start=start, end=stop, steps=num_gaussians)
        else:
            raise NotImplementedError('type_ must be either exp or linear')
        diff = th.diff(offset)
        diff = th.cat([diff[:1], diff])
        coeff = -0.5 / (diff**2)
        self.register_buffer('coeff', coeff)
        self.register_buffer('offset', offset)

    def forward(self, dist):
        dist = dist.clamp_min(self.start)
        dist = dist.clamp_max(self.stop)
        self.offset = self.offset.to(dist.device)
        self.coeff = self.coeff.to(dist.device)
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return th.exp(self.coeff * th.pow(dist, 2))

def get_beta_schedule(beta_schedule, num_timesteps, **kwargs):
    if beta_schedule == "quad":
        betas = np.linspace(kwargs["beta_start"] ** 0.5, 
                            kwargs["beta_end"] ** 0.5,
                            num_timesteps,
                            dtype=np.float32) ** 2
    elif beta_schedule == "linear":
        betas = np.linspace(kwargs["beta_start"], kwargs["beta_end"], num_timesteps, dtype=np.float32)
    elif beta_schedule == "const":
        betas = kwargs["beta_end"] * np.ones(num_timesteps, dtype=np.float32)
    elif beta_schedule == "jsd":
        betas = 1.0 / np.linspace(num_timesteps, 1, num_timesteps, dtype=np.float32)
    elif beta_schedule == "sigmoid":
        s = kwargs.get("s", 6)
        betas = np.linspace(-s, s, num_timesteps)
        betas = sigmoid(betas) * (kwargs["beta_end"] - kwargs["beta_start"]) + kwargs["beta_start"]
    elif beta_schedule == "cosine":
        s = kwargs.get("s", 0.008)
        betas = cosine_beta_schedule(num_timesteps, s=s)
    elif beta_schedule == "advance":
        scale_start = kwargs.get("scale_start", 0.999)
        scale_end = kwargs.get("scale_end", 0.001)
        width = kwargs.get("width", 2)
        betas, _ = advance_schedule(num_timesteps, scale_start, scale_end, width)
    elif beta_schedule == "segment":
        betas = segment_schedule(num_timesteps, kwargs["time_segment"], kwargs["segment_diff"])
    else:
        raise NotImplementedError(beta_schedule)

    assert betas.shape[0] == num_timesteps

    return betas

class GeneralCategoricalTransition(nn.Module):
    def __init__(self, betas, num_classes, init_prob=None, device="cuda:0"):
        super().__init__()
        self.eps = 1e-30
        self.num_classes = num_classes
        if init_prob is None:
            self.init_prob = np.ones(num_classes) / self.num_classes
        elif init_prob == "absorb":
            init_prob = 0.001 * np.ones(num_classes)
            init_prob[0] = 1.
            self.init_prob = init_prob / np.sum(init_prob)
        elif init_prob == "tomask":
            init_prob = 0.001 * np.ones(num_classes)
            init_prob[-1] = 1.
            self.init_prob = init_prob / np.sum(init_prob)
        elif init_prob == "uniform":
            self.init_prob = np.ones(num_classes) / num_classes
        else:
            self.init_prob = init_prob / np.sum(init_prob)
        
        self.betas = betas
        self.num_timesteps = len(betas)

        # construct transition matrics for q(x_t | x_{t-1})
        q_one_step_mats = [self._get_transition_mat(t) for t in range(0, self.num_timesteps)]
        q_one_step_mats = np.stack(q_one_step_mats, axis=0) # [T, K, K]

        # Construct transition matrics for q(x_t | x_0)
        q_mat_t = q_one_step_mats[0]
        q_mats = [q_mat_t]
        for t in range(1, self.num_timesteps):
            q_mat_t = q_mat_t @ q_one_step_mats[t]
            q_mats.append(q_mat_t)
        self.q_mats = th.from_numpy(np.stack(q_mats, axis=0)).to(th.float32).to(device) # [T, K, K]

        self.transpose_q_onestep_mats = th.from_numpy(np.transpose(q_one_step_mats, axes=[0, 2, 1])).to(th.float32).to(device)
    
    def _get_transition_mat(self, t):
        beta_t = self.betas[t]
        if self.init_prob is None:
            mat = np.full(shape=(self.num_classes, self.num_classes),
                          fill_value=beta_t/float(self.num_classes),
                          dtype=np.float32)
            diag_indices = np.diag_indices_from(mat)
            diag_val = 1. - beta_t * (self.num_classes-1.) / self.num_classes
            mat[diag_indices] = diag_val 
        else:
            mat = np.repeat(np.expand_dims(self.init_prob, 0), self.num_classes, axis=0)
            mat = beta_t * mat 
            mat_diag = np.eye(self.num_classes) * (1. - beta_t)
            mat = mat + mat_diag

        return mat

    def add_noise(self, v, time_step, batch):
        log_node_v0 = index_to_log_onehot(v, self.num_classes)
        v_perturbed, log_node_vt = self.q_vt_sample(log_node_v0, time_step, batch)
        v_perturbed = F.one_hot(v_perturbed, self.num_classes).float()
        return v_perturbed, log_node_vt, log_node_v0

    def q_vt_sample(self, log_v0, t, batch):
        # sample from q(vt | v0)
        log_q_vt_v0 = self.q_vt_pred(log_v0, t, batch)
        sample_class = log_sample_categorical(log_q_vt_v0)
        log_sample = index_to_log_onehot(sample_class, self.num_classes)
        return sample_class, log_sample

    def q_vt_pred(self, log_v0, t, batch):
        qt_mat = extract(self.q_mats, t, batch, ndim=1)
        q_vt = th.einsum("...i,...ij->...j", log_v0.exp(), qt_mat)
        return th.log(q_vt + self.eps).clamp_min(-32.)
    
    def q_v_posterior(self, log_v0, log_vt, t, batch):
        """
        q(vt-1|vt,v0) ~ q(vt|vt-1)q(vt-1|v0)
        """

        t_minus_1 = t - 1
        t_minus_1 = th.where(t_minus_1 < 0, th.zeros_like(t_minus_1), t_minus_1)

        fact1 = extract(self.transpose_q_onestep_mats, t, batch, ndim=1) 
        fact1 = th.einsum("bj,bjk->bk", th.exp(log_vt), fact1) # The probability of vt-1 constrained by vt

        fact2 = extract(self.q_mats, t_minus_1, batch, ndim=1)
        fact2 = th.einsum("bj,bjk->bk", th.exp(log_v0), fact2) # The probability of vt-1 constrained by v0

        t_expand = t[batch].unsqueeze(-1)
        out = th.log(fact1 + self.eps).clamp_min(-32.) + th.log(fact2 + self.eps).clamp_min(-32.)
        out = out - th.logsumexp(out, dim=-1, keepdim=True)
        out_t0 = log_v0
        out = th.where(t_expand==0, out_t0, out)
        return out
    
    def compute_v_Lt(self, log_v_real_post, log_v_pred_post, log_v0, t, batch):
        kl_v = categorical_kl(log_v_real_post, log_v_pred_post)
        null_v = - log_categorical(log_v0, log_v_pred_post)

        #ndim = log_v_real_post.ndim
        mask = (t == 0).float()[batch]
        loss = mask * null_v + (1 - mask) * kl_v

        return loss
    
    def sample_init(self, n):
        init_log_atom_vt = th.log(th.from_numpy(self.init_prob) + self.eps).clamp_min(-32.).to(self.q_mats.device)
        init_log_atom_vt = init_log_atom_vt.unsqueeze(0).repeat(n, 1)
        init_types = log_sample_categorical(init_log_atom_vt)
        init_onehot = F.one_hot(init_types, self.num_classes).float()
        log_vt = index_to_log_onehot(init_types, self.num_classes)
        return init_types, init_onehot, log_vt
    
class ContigousTransition(nn.Module):
    def __init__(self, betas, scaling=1., device="cuda:0"):
        super().__init__()
        self.scaling = scaling 
        alphas = 1. - betas 
        alphas_bar = np.cumprod(alphas, axis=0)
        alphas_bar_prev = np.concatenate([[1.], alphas_bar[:-1]])

        self.betas = th.from_numpy(betas)
        self.alphas = th.from_numpy(alphas)
        self.alphas_bar = th.from_numpy(alphas_bar).to(device)
        self.alphas_bar_prev = th.from_numpy(alphas_bar_prev).to(device)
        self.sqrt_recip_alphas_bar = th.from_numpy(np.sqrt(1.0 / alphas_bar))
        self.sqrt_recipm1_alphas_bar = th.from_numpy(np.sqrt(1.0 / alphas_bar - 1))

        self.coef_x0 = th.from_numpy(np.sqrt(alphas_bar_prev) * betas / (1 - alphas_bar)).to(device)
        self.coef_xt = th.from_numpy(np.sqrt(alphas) * (1 - alphas_bar_prev) / (1 - alphas_bar)).to(device)
        self.std = th.from_numpy(np.sqrt((1 - alphas_bar_prev) * betas / (1 - alphas_bar))).to(device)

    def add_noise(self, x, time_step, batch):
        x = x / self.scaling
        a_bar = self.alphas_bar.index_select(0, time_step)
        a_bar = a_bar.index_select(0, batch).unsqueeze(-1)
        noise = th.zeros_like(x).to(x.device)
        noise.normal_()
        pert = a_bar.sqrt() * x + (1 - a_bar).sqrt() * noise
        return pert
    
    def q_v_posterior(self, x_t, x_recon, t, batch):
        coef_x0 = extract(self.coef_x0, t, batch)
        coef_xt = extract(self.coef_xt, t, batch)

        time_zero = (t[batch] == 0).unsqueeze(-1)
        mu = coef_x0 * x_recon + coef_xt * x_t 
        sigma = extract(self.std, t, batch)
        x_prev = mu + sigma * th.randn_like(mu)
        x_prev = th.where(time_zero, mu, x_prev)
        return x_prev

def center_lig_pos(pos, lig_batch):
    #dtype = pos.dtype
    center = scatter(pos, lig_batch, dim=0, reduce="mean")
    pos = pos - center[lig_batch]
    return pos

def center_pock_lig_pos(lig_pos, pock_pos, lig_batch, pock_batch):
    #dtype = pos.dtype
    center = scatter(pock_pos, pock_batch, dim=0, reduce="mean")
    lig_pos = lig_pos - center[lig_batch]
    pock_pos = pock_pos - center[pock_batch]
    return lig_pos, pock_pos, center