import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from common.abstract_recommender import GeneralRecommender
from common.loss import BPRLoss, EmbLoss
from common.init import xavier_normal_initialization
from utils.utils import build_sim, build_knn_normalized_graph

class Permute(nn.Module):
    def __init__(self, dim: int, seed: int = 42):
        super().__init__()
        g = torch.Generator()
        g.manual_seed(seed)
        perm = torch.randperm(dim, generator=g)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(dim)
        self.register_buffer("perm", perm)
        self.register_buffer("inv_perm", inv_perm)

    def forward(self, x: torch.Tensor, reverse: bool = False):
        if not reverse:
            return x[:, self.perm]
        else:
            return x[:, self.inv_perm]

class STNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.to_s = nn.Linear(hidden_dim, out_dim)
        self.to_t = nn.Linear(hidden_dim, out_dim)
        self.s_scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, x_in: torch.Tensor):
        h = F.leaky_relu(self.fc1(x_in), 0.1)
        h = F.leaky_relu(self.fc2(h), 0.1)
        s = torch.clamp(torch.tanh(self.to_s(h)) * self.s_scale, -1.0, 1.0)
        t = self.to_t(h)
        return s, t

class AffineCoupling(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, mask_flip: bool = False):
        super().__init__()
        mask = torch.zeros(dim)
        mask[::2] = 1.0
        if mask_flip:
            mask = 1.0 - mask
        self.register_buffer("mask", mask)
        kept = int(mask.sum().item())
        changed = dim - kept
        self.dim = dim
        self.changed = changed
        self.kept = kept
        self.st_net = STNet(in_dim=kept, hidden_dim=hidden_dim, out_dim=changed)

    def forward(self, x: torch.Tensor, reverse: bool = False):
        m = self.mask
        kept_x = x[:, m.bool()]
        s, t = self.st_net(kept_x)
        y = x.clone()
        changed_idx = ~m.bool()
        if not reverse:
            y[:, changed_idx] = x[:, changed_idx] * torch.exp(s) + t
            logdet = s.sum(dim=-1)
        else:
            y[:, changed_idx] = (x[:, changed_idx] - t) * torch.exp(-s)
            logdet = -s.sum(dim=-1)
        return y, logdet

class RealNVPFlow(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, num_layers: int, seed: int = 42):
        super().__init__()
        self.num_layers = num_layers
        self.affine_couplings = nn.ModuleList([
            AffineCoupling(dim=dim, hidden_dim=hidden_dim, mask_flip=(i % 2 == 0))
            for i in range(num_layers)
        ])
        self.permutes = nn.ModuleList([
            Permute(dim, seed=seed + i) for i in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, reverse: bool = False):
        logdet = 0.0
        y = x
        if not reverse:
            for i, ac in enumerate(self.affine_couplings):
                y, logdet_i = ac(y, reverse=False)
                logdet += logdet_i
                y = self.permutes[i](y, reverse=False)
        else:
            for i in reversed(range(self.num_layers)):
                y = self.permutes[i](y, reverse=True)
                y, logdet_i = self.affine_couplings[i](y, reverse=True)
                logdet += logdet_i
        return y, logdet

class ConditionalFiLMMixer(nn.Module):
    def __init__(self, out_dim: int, hidden_dim: int = None, dropout: float = 0.0, gamma_mode: str = "1+tanh"):
        super().__init__()
        hidden_dim = hidden_dim or out_dim * 2
        self.out_dim = out_dim
        self.gamma_mode = gamma_mode
        self.base = nn.Sequential(
            nn.Linear(out_dim * 2, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.cond = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim * 2),
        )
        self.out = nn.Sequential(nn.Linear(out_dim, out_dim))
        nn.init.normal_(self.cond[-1].weight, std=1e-4)
        nn.init.zeros_(self.cond[-1].bias)
        self.gamma_amp = nn.Parameter(torch.tensor(0.1))

    def _apply_gamma(self, gamma_raw: torch.Tensor) -> torch.Tensor:
        if self.gamma_mode == "sigmoid":
            return torch.sigmoid(gamma_raw)
        if self.gamma_mode == "tanh":
            return torch.tanh(gamma_raw)
        if self.gamma_mode == "1+tanh":
            return 1.0 + torch.tanh(gamma_raw)
        if self.gamma_mode == "1+sigmoid":
            return 1.0 + torch.sigmoid(gamma_raw)
        raise ValueError(f"Unknown gamma_mode: {self.gamma_mode}")

    def forward(self, c_t: torch.Tensor, c_v: torch.Tensor, id_emb: torch.Tensor):
        h = self.base(torch.cat([c_t, c_v], dim=-1))
        gb = self.cond(id_emb)
        gamma_raw, beta = gb.chunk(2, dim=-1)
        gamma = self._apply_gamma(gamma_raw)
        h_mod = gamma * h + beta
        film_reg = gamma_raw.pow(2).mean() + beta.pow(2).mean()
        return self.out(h_mod), film_reg

class CausalFlow(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int, layers: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.t_flow = RealNVPFlow(out_dim * 2, hidden_dim, layers)
        self.v_flow = RealNVPFlow(out_dim * 2, hidden_dim, layers)
        self.c_flow = RealNVPFlow(out_dim * 3, hidden_dim, layers)
        self.mixer = ConditionalFiLMMixer(out_dim=self.out_dim, hidden_dim=self.hidden_dim)
        self.piror = torch.distributions.Normal(0, 1)

    def log_piror(self, x):
        return self.piror.log_prob(x).sum(-1)

    def forward(self, x: torch.Tensor, reverse: bool = False):
        if not reverse:
            t, v, id = x["t"], x["v"], x["item"]
            x_t, log_t = self.t_flow(t, reverse=False)
            c_t, s_t = x_t[:, : self.out_dim], x_t[:, self.out_dim :]
            x_v, log_v = self.v_flow(v, reverse=False)
            c_v, s_v = x_v[:, : self.out_dim], x_v[:, self.out_dim :]
            c, reg = self.mixer(c_t, c_v, id.weight)
            logdet = log_v + log_t
            piror = self.log_piror(x_t) + self.log_piror(x_v)
            logs = piror
            return logs, reg, logdet, c, s_t, s_v, c_t, c_v
        else:
            c_t, s_t, c_v, s_v = x["c_t"], x["s_t"], x["c_v"], x["s_v"]
            z_t = torch.cat([c_t, s_t], dim=1)
            z_v = torch.cat([c_v, s_v], dim=1)
            x_t, log_t = self.t_flow(z_t, reverse=True)
            x_v, log_v = self.v_flow(z_v, reverse=True)
            return x_t, x_v

class FeatureTransfer(nn.Module):
    def __init__(self, in_depth: int, out_depth: int, hidden_dim=256):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(in_depth, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, out_depth),
        )
        self.decode = nn.Sequential(
            nn.Linear(out_depth, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, in_depth),
        )
        self.activation = nn.LeakyReLU()

    def forward(self, x: torch.Tensor, reverse: bool = False):
        if not reverse:
            x = self.encode(x)
            return x
        else:
            x = self.decode(x)
            return x

class CalibFlow(GeneralRecommender):
    def __init__(self, config, dataloader):
        super().__init__(config, dataloader)
        self.emb_dim = config["embedding_size"]
        self.reg_weight = config["reg_weight"]
        self.flow_hidden_dim = config["flow_hidden_dim"]
        self.flow_num_blocks = config["flow_num_blocks"]
        self.knn_k = config["knn_k"]
        self.lambda_recon = config["lambda_recon"]
        self.lambda_kl = config["lambda_kl"]
        self.total_epochs = config["epochs"]
        self.interaction_matrix = dataloader.inter_matrix(form="coo").astype(np.float32)
        self.n_layers = config["n_layers"]
        self.n_ui_layers = config["n_ui_layers"]
        self.sparse = True
        self.epoch = 0
        self.user_emb = nn.Embedding(self.n_users, self.emb_dim)
        self.item_emb = nn.Embedding(self.n_items, self.emb_dim)
        self.t_linear = FeatureTransfer(in_depth=self.t_feat.shape[1], out_depth=self.emb_dim * 2)
        self.v_linear = FeatureTransfer(in_depth=self.v_feat.shape[1], out_depth=self.emb_dim * 2)
        self.causal_flow = CausalFlow(hidden_dim=self.flow_hidden_dim, out_dim=self.emb_dim, layers=self.flow_num_blocks)
        self.norm_adj_matrix = self.get_adj_mat()
        self.R_sprse_mat = self.R
        self.R = self.sparse_mx_to_torch_sparse_tensor(self.R).float().to(self.device)
        self.norm_adj_matrix = self.sparse_mx_to_torch_sparse_tensor(self.norm_adj_matrix).float().to(self.device)
        self.v_adj = build_sim(self.v_feat)
        self.v_adj = build_knn_normalized_graph(self.v_adj, topk=self.knn_k, is_sparse=self.sparse, norm_type="sym")
        self.t_adj = build_sim(self.t_feat)
        self.t_adj = build_knn_normalized_graph(self.t_adj, topk=self.knn_k, is_sparse=self.sparse, norm_type="sym")
        self.item_adj = self.max_pool_fusion()
        self.loss_bpr = BPRLoss()
        self.loss_reg = EmbLoss()
        self.apply(xavier_normal_initialization)
        self.pref_gate = nn.Sequential(
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.SiLU(),
            nn.Linear(self.emb_dim, 1),
            nn.Sigmoid(),
        )
        self.gate_v = nn.Sequential(nn.Linear(self.emb_dim, self.emb_dim), nn.Sigmoid())
        self.gate_t = nn.Sequential(nn.Linear(self.emb_dim, self.emb_dim), nn.Sigmoid())
        self.query_common = nn.Sequential(
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.SiLU(),
            nn.Linear(self.emb_dim, 1, bias=False),
        )
        self.gate_image_prefer = nn.Sequential(
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.SiLU(),
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.Sigmoid(),
        )
        self.gate_text_prefer = nn.Sequential(
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.SiLU(),
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.Sigmoid(),
        )
        self.softmax = nn.Softmax(dim=-1)
        self.alpha_c = nn.Parameter(torch.tensor(0.0))
        self.c_ln = nn.LayerNorm(self.emb_dim)
        self.c_scale = nn.Parameter(torch.tensor(1.0))
        self.hsic_ln = nn.LayerNorm(self.emb_dim, elementwise_affine=False)
        self.user_to_content = nn.Sequential(
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.LeakyReLU(),
            nn.Linear(self.emb_dim, self.emb_dim),
        )

    def get_adj_mat(self):
        adj_mat = sp.dok_matrix((self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32)
        adj_mat = adj_mat.tolil()
        R = self.interaction_matrix.tolil()
        adj_mat[: self.n_users, self.n_users :] = R
        adj_mat[self.n_users :, : self.n_users] = R.T
        adj_mat = adj_mat.todok()
        def normalized_adj_single(adj):
            rowsum = np.array(adj.sum(1))
            d_inv = np.power(rowsum, -0.5).flatten()
            d_inv[np.isinf(d_inv)] = 0.0
            d_mat_inv = sp.diags(d_inv)
            norm_adj = d_mat_inv.dot(adj_mat)
            norm_adj = norm_adj.dot(d_mat_inv)
            return norm_adj.tocoo()
        norm_adj_mat = normalized_adj_single(adj_mat)
        norm_adj_mat = norm_adj_mat.tolil()
        self.R = norm_adj_mat[: self.n_users, self.n_users :]
        return norm_adj_mat.tocsr()

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse.FloatTensor(indices, values, shape)

    def max_pool_fusion(self):
        img_adj = self.v_adj.coalesce()
        txt_adj = self.t_adj.coalesce()
        indices = torch.cat([img_adj.indices(), txt_adj.indices()], dim=1)
        values = torch.cat([img_adj.values(), txt_adj.values()], dim=0)
        unique_indices, inverse = torch.unique(indices, dim=1, return_inverse=True)
        fusion_values = torch.full((unique_indices.size(1),), float("-inf"), device=self.device)
        fusion_values.scatter_reduce_(0, inverse, values, reduce="amax", include_self=False)
        fusion_adj = torch.sparse_coo_tensor(unique_indices, fusion_values, img_adj.size()).coalesce()
        return fusion_adj

    def rbf_kernel(self, x, sigma=None, max_samples=1024):
        B, D = x.shape
        if sigma is None:
            with torch.no_grad():
                if B > max_samples:
                    idx = torch.randperm(B, device=x.device)[:max_samples]
                    x_sample = x[idx]
                else:
                    x_sample = x
                n = x_sample.size(0)
                x_norm = (x_sample**2).sum(dim=1, keepdim=True)
                dist2_sample = (x_norm + x_norm.t() - 2 * x_sample @ x_sample.t())
                iu = torch.triu_indices(n, n, offset=1, device=x.device)
                vals = dist2_sample[iu[0], iu[1]]
                sigma2 = vals.median() + 1e-6
        else:
            sigma2 = sigma**2
        x_norm_full = (x**2).sum(dim=1, keepdim=True)
        dist2_full = x_norm_full + x_norm_full.t() - 2 * x @ x.t()
        K = torch.exp(-dist2_full / (2 * sigma2))
        return K

    def hsic(self, x, y, sigma_x=None, sigma_y=None, max_batch=512):
        N = x.size(0)
        if N > max_batch:
            idx = torch.randperm(N, device=x.device)[:max_batch]
            x = x[idx]
            y = y[idx]
        B = x.size(0)
        K = self.rbf_kernel(x, sigma_x, max_samples=max_batch)
        L = self.rbf_kernel(y, sigma_y, max_samples=max_batch)
        H = torch.eye(B, device=x.device) - 1.0 / B * torch.ones(B, B, device=x.device)
        KH = K @ H
        LH = L @ H
        hsic_val = (KH * LH.t()).sum() / ((B - 1) ** 2)
        return hsic_val

    def get_disentanglement_loss(self, c, s, max_batch=512):
        if c.size(0) > max_batch:
            idx = torch.randperm(c.size(0), device=c.device)[:max_batch]
            c_sub = c[idx]
            s_sub = s[idx]
        else:
            c_sub = c
            s_sub = s
        hsic_val = self.hsic(c_sub, s_sub)
        ortho_loss = torch.mean(torch.sum(c_sub * s_sub, dim=-1) ** 2)
        return hsic_val + 0.1 * ortho_loss

    def forward(self, item_emb, img_feat, txt_feat):
        obs_dict = {
            "t": self.t_linear(txt_feat),
            "v": self.v_linear(img_feat),
            "item": item_emb,
        }
        logs_enc, flimreg, logdet, c, s_t, s_v, c_t, c_v = self.causal_flow(obs_dict, reverse=False)
        c_used = self.c_scale * self.c_ln(c)
        base_item = self.item_emb.weight + 0.2 * torch.tanh(self.alpha_c) * c_used
        g_v = 1.0 + 0.1 * torch.tanh(self.gate_v(s_v))
        image_item_embeds = base_item * g_v
        g_t = 1.0 + 0.1 * torch.tanh(self.gate_t(s_t))
        text_item_embeds = base_item * g_t
        item_embeds = base_item
        user_embeds = self.user_emb.weight
        ego_embeddings = torch.cat([user_embeds, item_embeds], dim=0)
        all_embeddings = [ego_embeddings]
        for i in range(self.n_ui_layers):
            side_embeddings = torch.sparse.mm(self.norm_adj_matrix, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1)
        content_embeds = all_embeddings
        for i in range(self.n_layers):
            image_item_embeds = torch.sparse.mm(self.v_adj, image_item_embeds)
        image_user_embeds = torch.sparse.mm(self.R, image_item_embeds)
        image_embeds = torch.cat([image_user_embeds, image_item_embeds], dim=0)
        for i in range(self.n_layers):
            text_item_embeds = torch.sparse.mm(self.t_adj, text_item_embeds)
        text_user_embeds = torch.sparse.mm(self.R, text_item_embeds)
        text_embeds = torch.cat([text_user_embeds, text_item_embeds], dim=0)
        att_common = torch.cat([self.query_common(image_embeds), self.query_common(text_embeds)], dim=-1)
        weight_common = self.softmax(att_common)
        common_embeds = (weight_common[:, 0].unsqueeze(dim=1) * image_embeds + weight_common[:, 1].unsqueeze(dim=1) * text_embeds)
        sep_image_embeds = image_embeds - common_embeds
        sep_text_embeds = text_embeds - common_embeds
        image_prefer = self.gate_image_prefer(content_embeds)
        text_prefer = self.gate_text_prefer(content_embeds)
        sep_image_embeds = torch.multiply(image_prefer, sep_image_embeds)
        sep_text_embeds = torch.multiply(text_prefer, sep_text_embeds)
        side_embeds = (sep_image_embeds + sep_text_embeds + common_embeds) / 3
        all_embeds = content_embeds + side_embeds
        all_embeddings_users, all_embeddings_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)
        if self.training:
            dec_in = {"c_t": c_t, "s_t": s_t, "c_v": c_v, "s_v": s_v}
            x_t, x_v = self.causal_flow(dec_in, reverse=True)
            t = self.t_linear(x_t, reverse=True)
            v = self.v_linear(x_v, reverse=True)
            return (all_embeddings_users, all_embeddings_items, side_embeds, content_embeds, t, v, c, s_t, s_v, c_t, c_v, logs_enc, logdet, flimreg)
        return all_embeddings_users, all_embeddings_items, c

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)
        regularizer = (1.0 / 2 * (users**2).sum() + 1.0 / 2 * (pos_items**2).sum() + 1.0 / 2 * (neg_items**2).sum())
        regularizer = regularizer / self.batch_size
        maxi = F.logsigmoid(pos_scores - neg_scores)
        mf_loss = -torch.mean(maxi)
        emb_loss = self.reg_weight * regularizer
        reg_loss = 0.0
        return mf_loss, emb_loss, reg_loss

    def InfoNCE(self, view1, view2, temperature: float, thr: float = 0.7, weight_decay: float = 0.5):
        v1 = F.normalize(view1, dim=-1)
        v2 = F.normalize(view2, dim=-1)
        sim = (v1 @ v2.T) / temperature
        B = sim.size(0)
        eye = torch.eye(B, device=sim.device, dtype=torch.bool)
        pos = sim[eye].view(B, 1)
        neg = sim.masked_fill(eye, -1e9)
        w = torch.ones_like(neg)
        w[neg > thr] = weight_decay
        w = w.masked_fill(eye, 0.0)
        neg_term = neg + torch.log(w + 1e-12)
        logits = torch.cat([pos, neg_term], dim=1)
        log_denom = torch.logsumexp(logits, dim=1)
        loss = -(pos.squeeze(1) - log_denom).mean()
        return loss

    def calculate_enhanced_alignment_loss(self, c_t, c_v, c_all, pos_items, neg_items, temp=0.1):
        p_ct, p_cv, p_c = c_t[pos_items], c_v[pos_items], c_all[pos_items]
        n_ct, n_cv = c_t[neg_items], c_v[neg_items]
        p_ct = F.normalize(p_ct, dim=-1)
        p_cv = F.normalize(p_cv, dim=-1)
        p_c = F.normalize(p_c, dim=-1).detach()
        n_ct = F.normalize(n_ct, dim=-1)
        n_cv = F.normalize(n_cv, dim=-1)
        def get_info_nce_loss(query, target, negatives):
            pos_sim = torch.exp(torch.sum(query * target, dim=-1) / temp)
            neg_sim = torch.matmul(query, negatives.T) / temp
            neg_sim_sum = torch.exp(neg_sim).sum(dim=-1)
            return -torch.log(pos_sim / (pos_sim + neg_sim_sum)).mean()
        all_negs = torch.cat([n_ct, n_cv], dim=0)
        loss_t = get_info_nce_loss(p_ct, p_c, all_negs)
        loss_v = get_info_nce_loss(p_cv, p_c, all_negs)
        return (loss_t + loss_v) / 2

    def calculate_loss(self, interaction, epoch_idx: int = 0):
        user, pos_item, neg_item = interaction
        (all_embeddings_users, all_embeddings_items, side_embeds, content_embeds, t, v, c, s_t, s_v, c_t, c_v, logs_enc, logdet, flimreg) = self.forward(self.item_emb, self.v_feat, self.t_feat)
        u_g_embeddings = all_embeddings_users[user]
        pos_i_g_embeddings = all_embeddings_items[pos_item]
        neg_i_g_embeddings = all_embeddings_items[neg_item]
        u = u_g_embeddings
        pos_c = c[pos_item]
        neg_c = c[neg_item]
        pos_s = (u.detach() * pos_c).sum(-1)
        neg_s = (u.detach() * neg_c).sum(-1)
        margin = 0.2
        bpr_c = F.relu(margin - (pos_s - neg_s)).mean()
        batch_mf_loss, batch_emb_loss, batch_reg_loss = self.bpr_loss(u_g_embeddings, pos_i_g_embeddings, neg_i_g_embeddings)
        side_embeds_users, side_embeds_items = torch.split(side_embeds, [self.n_users, self.n_items], dim=0)
        content_embeds_user, content_embeds_items = torch.split(content_embeds, [self.n_users, self.n_items], dim=0)
        cl_loss = self.InfoNCE(side_embeds_items[pos_item], content_embeds_items[pos_item], 0.2) + self.InfoNCE(side_embeds_users[user], content_embeds_user[user], 0.2)
        t_hat = F.normalize(t, dim=-1)
        t_gt = F.normalize(self.t_feat, dim=-1)
        t_recon = 1.0 - (t_hat * t_gt).sum(dim=-1).mean()
        v_hat = F.normalize(v, dim=-1)
        v_gt = F.normalize(self.v_feat, dim=-1)
        v_recon = 1.0 - (v_hat * v_gt).sum(dim=-1).mean()
        recon = (t_recon + v_recon) / 2
        c_t_n = self.hsic_ln(c_t)
        s_t_n = self.hsic_ln(s_t)
        c_v_n = self.hsic_ln(c_v)
        s_v_n = self.hsic_ln(s_v)
        hsic = self.hsic(c_t_n, s_t_n) + self.hsic(c_v_n, s_v_n)
        warmup = 15
        beta = min(1.0, self.epoch / warmup)
        flow_reg = -(logs_enc + beta * logdet).mean() + flimreg
        c_cl = self.calculate_enhanced_alignment_loss(c_t, c_v, c, pos_item, neg_item, temp=0.2)
        return (batch_mf_loss, recon * 1e-2, flow_reg * 1e-4, hsic * 1e-2, c_cl * 1e-3, cl_loss * 1e-3, batch_emb_loss, bpr_c * 1e-3)

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        user = interaction[0]
        restore_user_e, restore_item_e, c = self.forward(self.item_emb, self.v_feat, self.t_feat)
        u_embeddings = restore_user_e[user]
        scores = torch.matmul(u_embeddings, restore_item_e.transpose(0, 1)) + 0.1 * torch.matmul(u_embeddings, c.transpose(0, 1))
        return scores

    def pre_epoch_processing(self):
        self.epoch += 1