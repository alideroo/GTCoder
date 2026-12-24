import numpy as np
import os
import pandas as pd
import torch
import torch.nn.functional as F
from model.gtcoder import GTCoder


class GTCoderSynth:
    def __init__(self, tab, label_col=None, label_is_taught=True,
                 epochs=300, batch=512, lr=2e-4, C=32, d_z=128,
                 heads=4, n_layers=2, lam1=1.0, lam2=0.5, lam3=0.1,
                 tau=0.95, use_prior=True, use_cl=True,
                 use_tft=True, device=None, save_path=None):
        self.tab = tab
        self.epochs, self.batch, self.lr = epochs, batch, lr
        self.save_path = save_path
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.hparams = dict(C=C, d_z=d_z, heads=heads,
                             n_layers=n_layers, lam1=lam1,
                             lam2=lam2, lam3=lam3, tau=tau,
                             use_prior=use_prior, use_cl=use_cl,
                             use_tft=use_tft)
        self.device = device or ("cuda:0" if torch.cuda.is_available()
                                  else "cpu")
        if label_col is not None and label_col in tab.dis_cols:
            self.lab_idx = tab.dis_cols.index(label_col)
        else:
            self.lab_idx = None

    def fit(self, df, verbose=0):
        tab = self.tab
        if tab.label:
            counts = df[tab.label].value_counts()
            self.label_freq = (counts / counts.sum()).to_dict()
        else:
            self.label_freq = None
        x_con, x_dis = tab.encode(df)
        n_num = len(tab.con_cols)
        bs = min(self.batch, max(1, x_dis.shape[0] // 2 + 1))
        self.batch = bs
        self.num_stds = tab.scaler.scale_ if tab.scaler \
            else np.ones(max(n_num, 1))
        self.n_num = n_num
        self.cards = [len(tab.les[c].classes_) for c in tab.dis_cols]
        # class-balanced generation when the label is discrete
        self.lab_dim = self.cards[self.lab_idx] \
            if (self.lab_idx is not None and self.cards) else 0
        self.model = GTCoder(n_num, self.cards,
                                 **self.hparams,
                                 lab_dim=self.lab_dim). \
            to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        x_con = torch.tensor(x_con, dtype=torch.float32,
                              device=self.device)
        x_dis = torch.tensor(x_dis, dtype=torch.long,
                              device=self.device)
        stds = torch.tensor(self.num_stds, dtype=torch.float32,
                             device=self.device) if n_num else None
        n = len(x_con) if n_num else len(x_dis)
        dl = torch.utils.data.TensorDataset(
            x_con if n_num else torch.arange(n),
            x_dis if (self.cards or self.lab_idx is not None)
            else torch.arange(n)
        )
        loader = torch.utils.data.DataLoader(
            dl, batch_size=self.batch, shuffle=True)
        for ep in range(self.epochs):
            tot, nb = 0.0, 0
            for a, b in loader:
                if n_num:
                    xa = a.to(self.device)
                if self.cards or self.lab_idx is not None:
                    xb = b.to(self.device)
                loss, parts, _ = self.model.loss(
                    xa if n_num else None,
                    xb if self.cards else None,
                    stds if n_num else None,
                    lab_onehot=(F.one_hot(xb[:, self.lab_idx],
                                      self.lab_dim).float()
                                  if self.lab_dim else None))
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); nb += 1
            if verbose and (ep + 1) % 60 == 0:
                print(f"  ep{ep+1}: loss={tot/nb:.4f}")

        if self.lab_idx is not None and self.cards:
            with torch.no_grad():
                pm, pl = {}, {}
                labs_all = x_dis[:, self.lab_idx]
                for k in range(self.cards[self.lab_idx]):
                    m = (labs_all == k)
                    if m.sum() < 2:
                        continue
                    mu, logvar, _, _ = self.model.fusion_encode(
                        x_con if n_num else None,
                        x_dis)
                    mu = mu[m]; logvar = logvar[m]
                    pm[k] = mu.mean(0)
                    pl[k] = logvar.mean(0)
                self.post_mu = pm
                self.post_lv = pl
        else:
            self.post_mu, self.post_lv = None, None
        return self

    def sample(self, n):
        tab = self.tab
        lab_idx = self.lab_idx
        labs = None
        if lab_idx is not None and self.cards:
            vals = list(self.label_freq.keys())
            ps = [self.label_freq[v] for v in vals]
            le = self.tab.les[self.tab.label]
            labs = np.random.choice(
                [int(le.transform([v])[0]) for v in vals],
                size=n, p=ps)
            labs = torch.as_tensor(labs,
                                     device=self.device)
        with torch.no_grad():
            z_cond = None
            if lab_idx is not None and self.post_mu:
                keys = [int(l) for l in labs.cpu().numpy()]
                pu = torch.stack([self.post_mu[k] for k in keys])
                pv = torch.stack([self.post_lv[k] for k in keys])
                z_cond = pu + torch.randn_like(pu) * \
                    torch.exp(0.5 * pv)
            if self.model.use_prior and self.cards:
                x_dis_supply = []
                for j, c in enumerate(self.cards):
                    if j == lab_idx:
                        x_dis_supply.append(labs)
                    else:
                        x_dis_supply.append(
                            torch.randint(0, c, (n,),
                                            device=self.device))
                x_dis_supply = torch.stack(x_dis_supply, 1)
                mu_p, logvar_p = self.model.prior(x_dis_supply)
                z_p = mu_p + torch.randn_like(mu_p) * \
                    torch.exp(0.5 * logvar_p)
                if z_cond is not None:
                    z = 0.5 * z_p + 0.5 * z_cond
                else:
                    z = z_p
            elif z_cond is not None:
                z = z_cond
            else:
                z = torch.randn(n, self.model.d_z,
                                  device=self.device)
            if z_cond is not None:
                z = z_cond
            if self.lab_dim:
                lab_oh = F.one_hot(labs, self.lab_dim).float()
                hd = self.model.dec(torch.cat([z, lab_oh], -1))
            else:
                hd = self.model.dec(z)
            theta = self.model.theta(hd).squeeze(-1)
            if self.n_num:
                th = self.model.theta(hd).squeeze(-1)
                con = torch.stack(
                    [o(hd).squeeze(-1)
                     + th * torch.tanh(hd.amax(-1, keepdim=True)).squeeze(-1)
                     for o in self.model.num_out], 1)
                con = con + torch.randn_like(con)
                con = torch.nan_to_num(con, nan=0.0,
                                          posinf=1e6,
                                          neginf=-1e6)
                con = con.cpu().numpy()
            else:
                con = None
            if self.cards:
                d_pred = []
                for j, o in enumerate(self.model.dis_out):
                    if lab_idx is not None and j == lab_idx:
                        d_pred.append(labs.cpu())
                    else:
                        d_pred.append(o(hd).argmax(-1).cpu())
                dis = torch.stack(d_pred, 1).numpy()
            else:
                dis = np.zeros((n, 0), dtype=int)
        return tab.decode(con, dis)

    def cls_attention(self, df):
        x_con, x_dis = self.tab.encode(df)
        t_con = torch.tensor(x_con, dtype=torch.float32,
                              device=self.device) if self.n_num else None
        t_dis = torch.tensor(x_dis, dtype=torch.long,
                              device=self.device) if self.cards else None
        return self.model.cls_attention(t_con, t_dis). \
            mean(0).cpu().numpy()
