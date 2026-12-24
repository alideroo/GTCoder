import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class _Block(nn.Module):
    def __init__(self, d, heads, ff_mult=2, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff_mult * d), nn.ReLU(),
                                nn.Dropout(dropout),
                                nn.Linear(ff_mult * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, need_w=False):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=need_w,
                         average_attn_weights=True)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.norm2(x)))
        return (x, w) if need_w else (x, None)

class _Tokenizer(nn.Module):
    def __init__(self, n_num, cards, C):
        super().__init__()
        self.n_num = n_num
        self.num_tok = nn.ModuleList([nn.Linear(1, C) for _ in range(n_num)])
        self.dis_tok = nn.ModuleList([nn.Embedding(c, C) for c in cards])
        self.cls = nn.Parameter(torch.randn(C) * 0.02)

    def forward(self, x_num, x_dis):
        parts = [tok(x_num[:, j:j + 1])
                 for j, tok in enumerate(self.num_tok)] \
                + [tok(x_dis[:, j])
                   for j, tok in enumerate(self.dis_tok)]
        x_lex = torch.stack(parts, 1).mean(1)            # (B,C)
        toks = torch.stack(parts, 1)                     # (B,K,C)
        B = toks.shape[0]
        cls = self.cls.unsqueeze(0).expand(B, -1)
        return torch.cat([cls.unsqueeze(1), toks], 1), x_lex

class _PriorEncoder(nn.Module):
    def __init__(self, cards, d_z):
        super().__init__()
        self.cards = cards
        self.mu = nn.ModuleList([nn.Linear(c, d_z) for c in cards])
        self.logvar = nn.ModuleList([nn.Linear(c, d_z) for c in cards])

    def emb(self, j):
        return self.mu[j].weight.t()

    def forward(self, x_dis):
        mus, logvars = [], []
        for j in range(len(self.cards)):
            oh = F.one_hot(x_dis[:, j], self.cards[j]).float()
            mus.append(self.mu[j](oh))
            logvars.append(self.logvar[j](oh))
        mu = torch.stack(mus, 1).mean(1)          
        logvar = torch.stack(logvars, 1).mean(1)
        return mu, logvar

class GTCoder(nn.Module):
    def __init__(self, n_num, cards, C=32, d_z=128, heads=4, n_layers=2,
                 ff_mult=2, lam1=1.0, lam2=0.5, lam3=0.1, tau=0.95,
                 use_prior=True, use_cl=True, use_tft=True, lab_dim=0):
        super().__init__()
        assert (n_num + len(cards)) > 0, "no features"
        self.n_num, self.cards = n_num, cards
        self.d_z = d_z
        self.lab_dim = lab_dim
        self.tau = tau
        self.lam1, self.lam2, self.lam3 = lam1, lam2, lam3
        self.use_prior, self.use_cl, self.use_tft = \
            use_prior, use_cl, use_tft

        self_tok_dim = C
        self.tok = _Tokenizer(n_num, cards, C)
        if use_tft:
            self.blocks = nn.ModuleList(
                [_Block(C, heads, ff_mult, 0.1) for _ in range(n_layers)])

        fuse_dim = (2 * C) if use_tft else C
        self.mu_lin = nn.Linear(fuse_dim, d_z)
        self.logvar_lin = nn.Linear(fuse_dim, d_z)
        if use_prior and cards:
            self.prior = _PriorEncoder(cards, d_z)

        if use_cl and use_prior and cards:
            self.cl_head = nn.Linear(C, d_z)

        n_lab = 1 if getattr(self, "lab_dim", None) else 0

        self.dec = nn.Sequential(
            nn.Linear(d_z + self.lab_dim, d_z), nn.ReLU(),
            nn.Linear(d_z, d_z), nn.ReLU(),
            nn.Linear(d_z, self_tok_dim))
        self.theta = nn.Linear(self_tok_dim, 1) 
        self.num_out = nn.ModuleList([nn.Linear(C, 1) for _ in range(n_num)])
        self.dis_out = nn.ModuleList([nn.Linear(C, c) for c in cards])

    # -----------------------------------------------------------------
    def fusion_encode(self, x_num, x_dis):
        toks, x_lex = self.tok(x_num, x_dis)
        h = toks
        attn = None
        if self.use_tft:
            for b in self.blocks:
                h, w = b(h, need_w=True)
                attn = w
        cls_out = h[:, 0]
        fused = torch.cat([cls_out, x_lex], -1) if self.use_tft else x_lex
        mu = self.mu_lin(fused)
        logvar = self.logvar_lin(fused)
        return mu, logvar, h, attn

    def _reparam(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    # -----------------------------------------------------------------
    def loss(self, x_num, x_dis, stds, lab_onehot=None):

        mu, logvar, toks, attn = self.fusion_encode(x_num, x_dis)
        z0 = self._reparam(mu, logvar)
        L = mu.new_zeros(())
        parts = {}
        n_dis = len(self.cards)

        if self.use_prior and n_dis > 0:
            mu_p, logvar_p = self.prior(x_dis)
            log_q = -0.5 * (logvar.sum(-1) +
                            ((z0 - mu) ** 2 / logvar.exp()).sum(-1))
            log_p = -0.5 * (logvar_p.sum(-1) +
                            ((z0 - mu_p) ** 2 / logvar_p.exp()).sum(-1))
            parts["kl"] = (log_q - log_p).mean()
            L = L + self.lam1 * parts["kl"]
        elif not self.use_prior:
            parts["kl"] = (0.5 * (mu.pow(2).sum(-1)
                                   + logvar.exp().sum(-1)
                                   - logvar.sum(-1)
                                   - self.d_z)).mean()
            L = L + self.lam1 * parts["kl"]

        if self.use_cl and self.use_prior and n_dis > 0 \
                and getattr(self, "prior", None) is not None \
                and getattr(self, "cl_head", None) is not None:
            lcl = mu.new_zeros(())
            for j in range(n_dis):
                tok_j = toks[:, 1 + self.n_num + j]        # (B, C)
                w_f = self.cl_head(tok_j)                   # (B, d_z)
                w_l = self.prior.emb(j)                      # (L_j, d_z)
                sim = torch.exp(w_f @ w_l.t() / self.tau)    # (B, L_j)
                pos = x_dis[:, j]
                sim_pos = sim.gather(1, pos.unsqueeze(1)).squeeze(1)
                lcl = lcl + (-torch.log(sim_pos / sim.sum(-1) + 1e-12)).mean()
            parts["cl"] = lcl / n_dis
            L = L + self.lam2 * parts["cl"]

        hd_in = torch.cat([z0, lab_onehot], -1) if lab_onehot \
            is not None else z0
        h = self.dec(hd_in)
        theta = self.theta(h).squeeze(-1)        
        rec_err = mu.new_zeros(())
        if self.n_num > 0:
            errs = []
            th = self.theta(h).squeeze(-1)
            for j, o in enumerate(self.num_out):
                t_hat = o(h).squeeze(-1) + th * torch.tanh(h.amax(-1, keepdim=True)).squeeze(-1)
                stdj = float(max(stds[j], 1e-4))
                errs.append(((x_num[:, j] - t_hat) ** 2) / (2 * stdj ** 2)
                            + torch.log(1 + torch.exp(-th)
                                        + th.relu()))
            rec_err = rec_err + torch.stack(errs, 1).mean(-1)
        if n_dis > 0:
            ce = []
            for j, o in enumerate(self.dis_out):
                r = o(h)
                ce.append(F.cross_entropy(r, x_dis[:, j],
                                          reduction="none"))
            rec_err = rec_err + torch.stack(ce, 1).mean(-1)
        parts["rec"] = rec_err.mean()
        L = L + self.lam3 * parts["rec"]
        return L, parts, {"mu": mu, "logvar": logvar, "toks": toks,
                          "attn": attn, "h": h, "theta": theta}

    # -----------------------------------------------------------------
    def generate(self, n, device, label_col_idx=None, label_vals=None):
        with torch.no_grad():
            z = torch.randn(n, self.d_z, device=device)
            h = self.dec(z)
            theta = self.theta(h).squeeze(-1)
            cont = None
            if self.n_num > 0:
                th = self.theta(h).squeeze(-1)
                cont = torch.cat([o(h).squeeze(-1) +
                                  th * torch.tanh(h.amax(-1, keepdim=True)).squeeze(-1)
                                  for o in self.num_out], 1)
            disc = []
            if self.cards:
                for j, o in enumerate(self.dis_out):
                    if label_col_idx is not None and j == label_col_idx:
                        continue
                    disc.append(o(h).argmax(-1))
            if label_col_idx is not None:
                lab = np.asarray(label_vals)
                lab = np.resize(lab, n)
                disc.insert(label_col_idx,
                            torch.as_tensor(lab, device=device, dtype=torch.long))
            return cont.cpu().numpy() if cont is not None \
                else None, torch.stack(disc, 1).cpu().numpy() if disc \
                else None

    # -----------------------------------------------------------------
    @torch.no_grad()
    def cls_attention(self, x_num, x_dis):
        _, _, toks, attn = self.fusion_encode(x_num, x_dis)
        return attn[:, 0, :]
