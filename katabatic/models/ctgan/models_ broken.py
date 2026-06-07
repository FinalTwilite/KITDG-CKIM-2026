from __future__ import annotations

from typing import Any, Optional, Dict, List, Tuple
import os
import json
import importlib

import numpy as np
import pandas as pd

from katabatic.models.base_model import Model as BaseModel
from .utils import (
    infer_schema,
    fit_transformers,
    encode_df,
    decode_batch,
    build_conditioning,
    sample_conditions,
    ColumnMeta,
)


def _try_import(module: str):
    try:
        return importlib.import_module(module)
    except Exception:
        return None


class CTGANModel(BaseModel):
    """
    Internal CTGAN-style generator with conditional vectors over categoricals.
    - Encodes categoricals via one-hot; continuous via QuantileTransformer to Normal.
    - Torch backend: WGAN-GP with Gumbel-Softmax for categorical outputs.
    - NumPy backend: fast, dependency-light fallback for stability.
    """

    def __init__(
        self,
        *,
        epochs: int = 100,
        batch_size: int = 512,
        noise_dim: int = 128,
        generator_hidden: Tuple[int, ...] = (256, 256),
        discriminator_hidden: Tuple[int, ...] = (256, 256),
        lr: float = 2e-4,
        betas: Tuple[float, float] = (0.5, 0.9),
        lambda_gp: float = 10.0,
        use_gradient_penalty: bool = True,
        clip_value: float = 0.01,
        n_critic: int = 5,
        gumbel_tau: float = 0.2,
        seed: int = 42,
        device: Optional[str] = "cpu",
        backend: str = "torch",
    ) -> None:
        super().__init__()
        self.cfg = {
            "epochs": epochs,
            "batch_size": batch_size,
            "noise_dim": noise_dim,
            "generator_hidden": list(generator_hidden),
            "discriminator_hidden": list(discriminator_hidden),
            "lr": lr,
            "betas": list(betas),
            "lambda_gp": lambda_gp,
            "use_gradient_penalty": use_gradient_penalty,
            "clip_value": clip_value,
            "n_critic": n_critic,
            "gumbel_tau": gumbel_tau,
            "seed": seed,
            "device": device,
            "backend": backend,
        }
        self.schema: List[ColumnMeta] | None = None
        self.output_order: List[str] = []
        self.cat_blocks: Dict[str, Tuple[int, int]] = {}
        self.cond_blocks: Dict[str, Tuple[int, int]] = {}
        self.empirical_probs: Dict[str, np.ndarray] = {}
        self._train_df: Optional[pd.DataFrame] = None

        # Torch-related members (only set when backend == 'torch')
        self.generator = None
        self.discriminator = None
        self._enc_dim: int = 0
        self._cond_dim: int = 0
        self._device = None

    def _cond_loss(self, fake, c1, m1):
        """
        Cross-entropy loss on the conditioned categorical block.

        Mirrors SDV's _cond_loss: iterates output_info_list and applies
        cross_entropy only to the discrete (softmax) columns selected by
        the one-hot mask m1, then normalises by batch size.

        Args:
            fake:  Raw generator output (pre-activation), shape (B, enc_dim).
            c1:    Conditional vector, shape (B, cond_dim).
            m1:    Binary mask indicating which categorical column was
                   conditioned on for each sample, shape (B, n_cat_cols).
        """
        import torch
        import torch.nn.functional as F

        loss = []
        st = 0
        st_c = 0
        cat_col_idx = 0

        for name in self.output_order:
            if name in self.cat_blocks:
                start, end = self.cat_blocks[name]
                size = end - start
                # Cross-entropy between raw logits and the argmax of the
                # one-hot condition vector for this categorical block.
                ce = F.cross_entropy(
                    fake[:, start:end],
                    torch.argmax(c1[:, start:end], dim=1),
                    reduction='none',
                )
                loss.append(ce)
                cat_col_idx += 1
            # continuous columns contribute nothing to cond_loss

        if not loss:
            return torch.tensor(0.0, device=fake.device)

        # Stack to (B, n_cat_cols) and weight by the selection mask m1
        loss_stack = torch.stack(loss, dim=1)   # (B, n_cat_cols)
        return (loss_stack * m1).sum() / fake.size(0)

    @classmethod
    def get_required_dependencies(cls) -> list[str]:
        # Torch is only required for the torch backend.
        return ["torch", "sklearn"]

    def _build_torch_networks(self, torch, nn) -> None:
        in_g = self.cfg["noise_dim"] + self._cond_dim
        out_g = self._enc_dim
        in_d = self._enc_dim + self._cond_dim

        class Residual(nn.Module):
            def __init__(self, i, o):
                super().__init__()
                self.fc   = nn.Linear(i, o)
                self.bn   = nn.BatchNorm1d(o)
                self.relu = nn.ReLU()

            def forward(self, x):
                out = self.relu(self.bn(self.fc(x)))
                return torch.cat([out, x], dim=1)   # skip connection grows dim

        class Generator(nn.Module):
            def __init__(self, embedding_dim, hidden, data_dim):
                super().__init__()
                dim = embedding_dim
                seq = []
                for h in hidden:
                    seq.append(Residual(dim, h))
                    dim += h                          # dim grows with each residual
                seq.append(nn.Linear(dim, data_dim))
                self.seq = nn.Sequential(*seq)

            def forward(self, x):
                return self.seq(x)

        class SDVDiscriminator(nn.Module):
            def __init__(self, input_dim, hidden, pac=10):
                super().__init__()
                dim = input_dim * pac
                self.pac    = pac
                self.pacdim = dim
                seq = []
                for h in hidden:
                    seq += [nn.Linear(dim, h), nn.LeakyReLU(0.2), nn.Dropout(0.5)]
                    dim = h
                seq.append(nn.Linear(dim, 1))
                self.seq = nn.Sequential(*seq)

            def forward(self, x):
                assert x.size(0) % self.pac == 0
                return self.seq(x.view(-1, self.pacdim))

            def calc_gradient_penalty(self, real, fake, device, pac, lambda_=10):
                alpha = torch.rand(real.size(0) // pac, 1, 1, device=device)
                alpha = alpha.repeat(1, pac, real.size(1)).view(-1, real.size(1))
                interpolates = alpha * real + (1 - alpha) * fake
                disc_interpolates = self(interpolates)
                gradients = torch.autograd.grad(
                    outputs=disc_interpolates,
                    inputs=interpolates,
                    grad_outputs=torch.ones(disc_interpolates.size(), device=device),
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True,
                )[0]
                gradients_view = gradients.view(-1, pac * real.size(1)).norm(2, dim=1) - 1
                return ((gradients_view) ** 2).mean() * lambda_

        pac = 10
        self.pac = pac
        self.generator = Generator(
            in_g, self.cfg["generator_hidden"], out_g
        ).to(self._device)
        self.discriminator = SDVDiscriminator(
            self._enc_dim + self._cond_dim,
            self.cfg["discriminator_hidden"],
            pac=pac,
        ).to(self._device)

    def _gumbelize_cats(self, logits) -> Any:
        torch = _try_import("torch")
        F     = _try_import("torch.nn.functional")
        out   = []
        for name in self.output_order:
            if name in self.cat_blocks:
                start, end = self.cat_blocks[name]
                block = logits[:, start:end]
                out.append(F.gumbel_softmax(
                    block, tau=self.cfg["gumbel_tau"], hard=False, dim=1))
            else:
                # Locate continuous column position by scanning cat_blocks
                # to find the right offset — simpler: keep a running ptr.
                pass   # handled below via ptr-based loop

        # Rebuild with a pointer so continuous columns are included correctly.
        out   = []
        ptr   = 0
        for name in self.output_order:
            if name in self.cat_blocks:
                start, end = self.cat_blocks[name]
                size  = end - start
                block = logits[:, ptr : ptr + size]
                out.append(F.gumbel_softmax(
                    block, tau=self.cfg["gumbel_tau"], hard=False, dim=1))
                ptr += size
            else:
                val = torch.tanh(logits[:, ptr : ptr + 1])
                out.append(val)
                ptr += 1
        return torch.cat(out, dim=1)

    def _forward_generator(self, torch, z, cond):
        logits = self.generator(torch.cat([z, cond], dim=1))
        return self._gumbelize_cats(logits)

    def train(
        self,
        data_dir: str,
        synthetic_dir: Optional[str] = None,
        *args,
        **kwargs,
    ) -> "CTGANModel":
        # ------------------------------------------------------------------ #
        # Load data
        # ------------------------------------------------------------------ #
        train_full = os.path.join(data_dir, "train_full.csv")
        x_path     = os.path.join(data_dir, "x_train.csv")
        y_path     = os.path.join(data_dir, "y_train.csv")
        if os.path.exists(train_full):
            df = pd.read_csv(train_full)
        else:
            if not (os.path.exists(x_path) and os.path.exists(y_path)):
                raise FileNotFoundError(
                    f"Could not find training data in {data_dir}. "
                    "Expected train_full.csv or x_train.csv/y_train.csv.")
            X = pd.read_csv(x_path)
            y = pd.read_csv(y_path)
            if y.shape[1] != 1:
                raise ValueError(
                    "y_train.csv must have exactly one column (the target).")
            y_col = y.columns[0]
            df    = pd.concat([X, y[y_col]], axis=1)

        self._train_df = df.copy()

        # ------------------------------------------------------------------ #
        # Schema & encoders
        # ------------------------------------------------------------------ #
        self.schema = infer_schema(df)
        fit_transformers(df, self.schema)

        backend = (self.cfg.get("backend") or "torch").lower()

        if backend == "torch":
            torch      = _try_import("torch")
            nn         = _try_import("torch.nn")
            data_utils = _try_import("torch.utils.data")
            F          = _try_import("torch.nn.functional")

            if None in (torch, nn, data_utils, F):
                # PyTorch unavailable — fall through to NumPy backend
                self.is_fitted = True
            else:
                torch.manual_seed(self.cfg["seed"])

                enc, self.cat_blocks, self.output_order = encode_df(df, self.schema)
                cond_full, self.cond_blocks = build_conditioning(df, self.schema)

                # n_samples is the row count of the encoded data
                n_samples = enc.shape[0]

                # Empirical (log-frequency) probabilities per categorical column
                self.empirical_probs = {}
                for col in self.schema:
                    if col.kind == 'categorical':
                        start, end = self.cond_blocks[col.name]
                        counts     = cond_full[:, start:end].sum(axis=0) + 1e-8
                        log_counts = np.log(counts + 1)
                        p          = log_counts / log_counts.sum()
                        self.empirical_probs[col.name] = p.astype(np.float32)

                self._enc_dim  = int(enc.shape[1])
                self._cond_dim = int(cond_full.shape[1])
                self._device   = torch.device(
                    self.cfg["device"] or (
                        "cuda" if torch.cuda.is_available() else "cpu"))

                self._build_torch_networks(torch, nn)

                # Pre-convert full arrays to tensors for fast row indexing
                enc_t  = torch.tensor(enc,       dtype=torch.float32)
                cond_t = torch.tensor(cond_full, dtype=torch.float32)

                G = self.generator
                D = self.discriminator

                g_opt = torch.optim.Adam(
                    G.parameters(),
                    lr=self.cfg["lr"],
                    betas=tuple(self.cfg["betas"]),
                    weight_decay=1e-6,
                )
                d_opt = torch.optim.Adam(
                    D.parameters(),
                    lr=self.cfg["lr"],
                    betas=tuple(self.cfg["betas"]),
                    weight_decay=1e-6,
                )

                bsz              = self.cfg["batch_size"]
                steps_per_epoch  = max(n_samples // bsz, 1)
                cat_col_names    = [c.name for c in self.schema if c.kind == 'categorical']
                # Number of categorical columns — used to build the m1 mask
                n_cat_cols       = len(cat_col_names)

                G.train()
                D.train()

                for _ in range(self.cfg["epochs"]):
                    for _ in range(steps_per_epoch):

                        # -------------------------------------------------- #
                        # SDV training-by-sampling:
                        #   1. Pick a categorical column proportional to log-freq
                        #   2. Pick a category value within that column
                        #   3. Sample rows whose real condition matches that value
                        # -------------------------------------------------- #
                        col_idx  = np.random.choice(n_cat_cols)
                        col_name = cat_col_names[col_idx]
                        col_probs = self.empirical_probs[col_name]
                        cat_idx   = int(np.random.choice(len(col_probs), p=col_probs))
                        start, end = self.cond_blocks[col_name]

                        matching = np.where(cond_full[:, start + cat_idx] == 1)[0]
                        if len(matching) == 0:
                            matching = np.arange(n_samples)

                        # PAC discriminator requires batch divisible by pac
                        effective_bsz = bsz - (bsz % self.pac)
                        chosen        = np.random.choice(
                            matching, size=effective_bsz,
                            replace=len(matching) < effective_bsz)

                        real_batch = enc_t[chosen].to(self._device)
                        real_cond  = cond_t[chosen].to(self._device)

                        # Fixed condition vector: one-hot on the chosen category
                        cond_fake_np = np.zeros(
                            (effective_bsz, self._cond_dim), dtype=np.float32)
                        cond_fake_np[:, start + cat_idx] = 1.0
                        c1 = torch.tensor(cond_fake_np,
                                          dtype=torch.float32, device=self._device)

                        # m1 mask: which cat-column index was conditioned on
                        # Shape (B, n_cat_cols) — mirrors SDV's m1 tensor
                        m1_np = np.zeros(
                            (effective_bsz, n_cat_cols), dtype=np.float32)
                        m1_np[:, col_idx] = 1.0
                        m1 = torch.tensor(m1_np,
                                          dtype=torch.float32, device=self._device)

                        # -------------------------------------------------- #
                        # Discriminator update (n_critic steps)
                        # -------------------------------------------------- #
                        for _ in range(self.cfg["n_critic"]):
                            z = torch.randn(
                                effective_bsz, self.cfg["noise_dim"],
                                device=self._device)

                            fakeact = self._forward_generator(torch, z, c1)

                            # Shuffle real batch (SDV: c2 = c1[perm])
                            perm       = np.random.permutation(effective_bsz)
                            c2         = c1[perm]
                            real_perm  = real_batch[perm]

                            fake_cat = torch.cat([fakeact, c1],       dim=1)
                            real_cat = torch.cat([real_perm, c2],     dim=1)

                            pen    = D.calc_gradient_penalty(
                                real_cat, fake_cat, self._device, self.pac,
                                lambda_=self.cfg["lambda_gp"])
                            loss_d = -(torch.mean(D(real_cat))
                                       - torch.mean(D(fake_cat)))

                            d_opt.zero_grad(set_to_none=False)
                            pen.backward(retain_graph=True)
                            loss_d.backward()
                            d_opt.step()

                        # -------------------------------------------------- #
                        # Generator update
                        # -------------------------------------------------- #
                        z       = torch.randn(
                            effective_bsz, self.cfg["noise_dim"],
                            device=self._device)
                        # Raw logits (pre-activation) needed for cond_loss
                        logits  = self.generator(torch.cat([z, c1], dim=1))
                        fakeact = self._gumbelize_cats(logits)

                        y_fake = D(torch.cat([fakeact, c1], dim=1))

                        # Conditional cross-entropy uses the m1 mask (SDV-style)
                        cross_entropy = self._cond_loss(logits, c1, m1)
                        loss_g = -torch.mean(y_fake) + cross_entropy

                        g_opt.zero_grad(set_to_none=False)
                        loss_g.backward()
                        g_opt.step()

                self.is_fitted = True

        else:
            # NumPy backend: skip NN training, rely on sample() fallback
            self.is_fitted = True

        # ------------------------------------------------------------------ #
        # Save outputs
        # ------------------------------------------------------------------ #
        synth_dir = synthetic_dir
        if not synth_dir:
            dataset_name = os.path.basename(
                os.path.normpath(data_dir)) or "dataset"
            synth_dir = os.path.join("synthetic", dataset_name, "ctgan")
        os.makedirs(synth_dir, exist_ok=True)

        df_s  = self.sample(n=len(df))
        label = df.columns[-1]

        print(f"[CTGAN] Synthetic label distribution:\n"
              f"{df_s[label].value_counts(normalize=True)}")
        for col in self.schema:
            if col.kind == 'categorical':
                print(f"[CTGAN] Synthetic {col.name} distribution:\n"
                      f"{df_s[col.name].value_counts(normalize=True)}")
        print(f"[CTGAN] Real label distribution:\n"
              f"{df[label].value_counts(normalize=True)}")
        for col in self.schema:
            if col.kind == 'categorical':
                print(f"[CTGAN] Real {col.name} distribution:\n"
                      f"{df[col.name].value_counts(normalize=True)}")

        x_synth = df_s[df.columns[:-1]].copy()
        y_synth = df_s[[label]].copy()

        # Align column names with real X if possible
        real_x_train_path = os.path.join(data_dir, "x_train.csv")
        try:
            real_cols = pd.read_csv(
                real_x_train_path, nrows=0).columns.tolist()
            if len(real_cols) == x_synth.shape[1]:
                x_synth.columns = real_cols
                x_synth = x_synth.reindex(columns=real_cols)
        except Exception:
            pass

        x_path_out = os.path.join(synth_dir, "x_synth.csv")
        y_path_out = os.path.join(synth_dir, "y_synth.csv")
        x_synth.to_csv(x_path_out, index=False)
        y_synth.to_csv(y_path_out, index=False, header=True)

        meta = {
            "schema": {
                "columns": df.columns.tolist(),
                "label":   label,
                "dtypes":  {c: str(df[c].dtype) for c in df.columns},
                "categorical_columns": [
                    c.name for c in self.schema or [] if c.kind == 'categorical'
                ],
            },
            "training": self.cfg,
        }
        with open(os.path.join(synth_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"[CTGAN] Synthetic data saved:\n"
              f"  X -> {x_path_out}\n  y -> {y_path_out}")
        return self

    def evaluate(self, *args, **kwargs) -> float:
        if not self.is_fitted:
            raise RuntimeError("Call train() before evaluate().")
        return 0.0

    def sample(
        self,
        n: Optional[int] = None,
        conditional: Optional[Dict[str, Any]] = None,
        *args,
        **kwargs,
    ) -> pd.DataFrame:
        if not self.is_fitted or self.schema is None:
            raise RuntimeError("Call train() before sample().")

        backend = (self.cfg.get("backend") or "torch").lower()

        if backend == "torch" and self.generator is not None:
            torch = _try_import("torch")
            if torch is None:
                backend = "numpy"
            else:
                batch = int(n) if n is not None else 1000
                self.generator.eval()
                all_rows: List[pd.DataFrame] = []

                with torch.no_grad():
                    remain = batch
                    while remain > 0:
                        bsz    = min(1024, remain)
                        remain -= bsz

                        z = torch.randn(
                            bsz, self.cfg["noise_dim"], device=self._device)

                        if conditional and len(conditional) == 1 and self.cond_blocks:
                            name, val = next(iter(conditional.items()))
                            cond = np.zeros(
                                (bsz, self._cond_dim), dtype=np.float32)
                            if name in self.cond_blocks:
                                start, end = self.cond_blocks[name]
                                cats = next(
                                    (c.categories for c in self.schema
                                     if c.name == name), [])
                                if cats:
                                    try:
                                        idx = list(cats).index(str(val))
                                        cond[:, start + idx] = 1.0
                                    except ValueError:
                                        pass
                            cond_t = torch.tensor(
                                cond, dtype=torch.float32, device=self._device)
                        else:
                            cond_np = sample_conditions(
                                bsz, self.schema,
                                self.cond_blocks, self.empirical_probs)
                            cond_t = torch.tensor(
                                cond_np, dtype=torch.float32, device=self._device)

                        enc_fake = self._forward_generator(
                            torch, z, cond_t).cpu().numpy()
                        df_batch = decode_batch(enc_fake, self.schema)
                        all_rows.append(df_batch)

                df_out      = pd.concat(all_rows, axis=0).reset_index(drop=True)
                ordered_cols = [c.name for c in self.schema]
                return df_out[ordered_cols]

        # ------------------------------------------------------------------ #
        # NumPy fallback
        # ------------------------------------------------------------------ #
        n_rows   = int(n) if n is not None else (
            len(self._train_df) if self._train_df is not None else 1000)
        rows: Dict[str, list] = {c.name: [] for c in self.schema}
        rng      = np.random.default_rng(self.cfg.get("seed", 42))
        train_df = self._train_df

        for _ in range(n_rows):
            for col in self.schema:
                if col.kind == 'categorical':
                    cats = col.categories or []
                    if train_df is not None and len(cats) > 0:
                        counts = (
                            train_df[col.name].astype(str)
                            .value_counts()
                            .reindex(cats, fill_value=0)
                            .values + 1e-8
                        )
                        p      = counts / counts.sum()
                        choice = rng.choice(cats, p=p)
                        rows[col.name].append(choice)
                    else:
                        rows[col.name].append(
                            rng.choice(cats) if len(cats) else None)
                else:
                    qt = col.qt
                    if train_df is not None and qt is not None:
                        vals  = train_df[[col.name]].astype(float)
                        norm  = qt.transform(vals)
                        mu    = float(norm.mean())
                        sigma = float(norm.std() + 1e-6)
                        z     = rng.normal(mu, sigma)
                        orig  = float(
                            qt.inverse_transform(np.array([[z]])).ravel()[0])
                        rows[col.name].append(orig)
                    else:
                        rows[col.name].append(0.0)

        df_out      = pd.DataFrame(rows)
        ordered_cols = [c.name for c in self.schema]
        return df_out[ordered_cols]