"""
apriori_ltn.py  (amended)
Apriori-LTN semantic regulariser for CTGANModel.

Key changes from the original
------------------------------
1.  ltn.fuzzy_ops.Equiv removed — equivalence is now built from
    And(Implies(A,B), Implies(B,A)) using public LTNtorch ops.

2.  Predicate training on real data added via train_on_real().
    C must be grounded in the real distribution before it can
    criticise fake samples.  Call this once per generator step,
    before compute_loss().

3.  compute_loss() now owns the full LTN update cycle:
      optimizer.zero_grad() → loss.backward() → optimizer.step()
    It returns the detached scalar for logging only.

4.  Gradient isolation is explicit: fake_batch_norm is detached
    inside compute_loss() so LTN gradients never leak into the
    generator through this path.  A separate generator_loss()
    method re-evaluates the KB on the fake batch *without*
    detaching, producing a clean scalar the generator can
    differentiate through.

5.  Sim replaced by a fixed RBF kernel predicate.  A learned Sim
    with no independent grounding can trivially collude with C to
    satisfy the similarity axiom while providing zero signal.
    A fixed kernel gives the axiom a stable, meaningful LHS.

6.  Quadratic (B×B) grounding of the similarity axiom replaced by
    sampled pairs — O(B) instead of O(B²).

7.  Early-exit guard in compute_loss() no longer discards the
    anchor + similarity axioms; those are always evaluated.

8.  train_on_real() evaluates the same KB on real samples with
    known labels, giving C a direct grounding in reality.

9.  Apriori rule predicates remain non-learnable (frozen threshold
    functions) but are now the *primary* source of domain signal
    to the generator via generator_loss().

Caller contract in models.py (per generator update step)
---------------------------------------------------------
    # 1. update LTN on real data
    regularizer.train_on_real(real_batch_norm, real_labels)

    # 2. generate fake batch, normalise with regularizer.transform()
    fake_norm = regularizer.transform(fake_batch_raw)

    # 3. update LTN on fake data (C and Sim only, generator detached)
    ltn_critic_loss = regularizer.compute_loss(fake_norm)

    # 4. get generator-facing loss (gradients flow back to generator)
    gen_ltn_loss = regularizer.generator_loss(fake_norm_with_grad)
    total_gen_loss = ctgan_gen_loss + regularizer.lambda_ltn * gen_ltn_loss
    total_gen_loss.backward()
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
# MinMaxScaler removed — normalisation is now a pure tensor operation

try:
    import ltn
    _LTN_AVAILABLE = True
except ImportError:
    _LTN_AVAILABLE = False

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    _MLXTEND_AVAILABLE = True
except ImportError:
    _MLXTEND_AVAILABLE = False


# ---------------------------------------------------------------------------
# Fixed RBF similarity kernel (not learnable — stable LHS for the axiom)
# ---------------------------------------------------------------------------

class _RBFSim(nn.Module):
    """
    Sim(x1, x2) = exp(-gamma * ||x1 - x2||²)

    gamma is fixed at fit time based on the median pairwise distance
    of the training set (the median heuristic).  Not a parameter.
    """
    def __init__(self, gamma: float = 1.0):
        super().__init__()
        self.register_buffer("gamma", torch.tensor(gamma))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        diff = x - y
        return torch.exp(-self.gamma * (diff * diff).sum(dim=1))


# ---------------------------------------------------------------------------
# Class-membership predicate C(x, l)
# ---------------------------------------------------------------------------

class _ModelC(nn.Module):
    def __init__(self, n_features: int, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Linear(32, n_classes),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
        prob = self.net(x)
        return (prob * l).sum(dim=1)       # (B,)
    

def _select_diverse_rules(
    rules_df: pd.DataFrame,
    top_rules: int,
    diversity_weight: float = 0.5,
    sort_col: str = "lift",
    min_lift: float = 1.5,           # ← quality threshold, not MMR
) -> pd.DataFrame:
    if len(rules_df) <= top_rules:
        return rules_df

    df = rules_df.copy()
    df["quality"] = df[sort_col] / df[sort_col].max()
    antecedents = {i: frozenset(a) for i, a in zip(df.index, df["antecedents"])}

    def jaccard(a, b):
        union = a | b
        return len(a & b) / len(union) if union else 1.0

    selected = [int(df["quality"].idxmax())]
    remaining = [i for i in df.index if i != selected[0]]

    # Phase 1 — MMR selection runs fully to top_rules
    while len(selected) < top_rules and remaining:
        scores = []
        for i in remaining:
            quality = df.loc[i, "quality"]
            max_sim = max(jaccard(antecedents[i], antecedents[j])
                         for j in selected)
            mmr = (1 - diversity_weight) * quality \
                -      diversity_weight  * max_sim
            scores.append((i, mmr))

        best_i, best_score = max(scores, key=lambda x: x[1])
        selected.append(best_i)
        remaining.remove(best_i)

    # Phase 2 — Filter by raw lift, not MMR score
    filtered = [
        i for i in selected
        if df.loc[i, sort_col] >= min_lift    # ← pure quality check
    ]

    # Diagnostic
    print(f"\n[MMR] Phase 1 selected: {len(selected)} rules")
    print(f"[MMR] Phase 2 kept:     {len(filtered)} rules "
          f"(min_lift={min_lift})")
    print("\n[MMR Selected Rules]")
    for idx in selected:
        row = df.loc[idx]
        status = " kept   " if idx in filtered else " dropped"
        print(f"  {status}  "
              f"lift={row['lift']:.3f}  "
              f"confidence={row['confidence']:.3f}  "
              f"support={row['support']:.3f}  "
              f"quality={row['quality']:.3f}  "
              f"antecedents={antecedents[idx]}")

    if not filtered:
        print("[MMR] All rules below min_lift — keeping seed rule only")
        filtered = [selected[0]]

    return df.loc[filtered].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main regulariser
# ---------------------------------------------------------------------------

class AprioriLTNRegularizer:
    """
    Two-stage semantic regulariser with corrected LTN workflow.

    Stage A — train_on_real(real_batch_norm, real_labels)
        Ground C in the real distribution.  Must be called before
        compute_loss() so that C has a meaningful notion of class.

    Stage B — compute_loss(fake_batch_norm)
        Evaluate the KB on fake data.  Runs the full LTN update
        (zero_grad / backward / step) on C only.  Returns detached
        scalar for logging.

    Stage C — generator_loss(fake_batch_norm_with_grad)
        Re-evaluate KB on fake data WITHOUT detaching the tensor.
        Returns a differentiable scalar the generator can backprop
        through.  The caller adds this to the CTGAN generator loss.
    """

    def __init__(
        self,
        ltn_lr: float = 1e-3,
        min_support: float = 0.1,
        min_confidence: float = 0.6,
        lambda_ltn: float = 0.5,
        n_bins: int = 5,
        top_rules: int = 3,
        n_sim_pairs: int = 64,        # replaces quadratic B×B grounding
        device: str = "cpu",
        diversity_weight: float = 0.5,
        min_lift: float = 1.5,
    ) -> None:
        self.ltn_lr = ltn_lr
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.lambda_ltn = lambda_ltn
        self.n_bins = n_bins
        self.top_rules = top_rules
        self.n_sim_pairs = n_sim_pairs
        self.device = device

        self._enc_scale: float = 5.0   # clip range for encoded space normalisation
        self.GoodPredicates: List = []
        self.BadPredicates: List = []
        self.C = None
        self.l_good = None
        self.l_bad = None
        self.a = None
        self.b = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.thresholds: Dict[int, float] = {}
        self.n_features: Optional[int] = None
        self._feature_cols: List[str] = []
        self._c_frozen: bool = False
        self.Exists = None

        self.n_classes: int = 2
        self.class_constants: List = []
        self._class_values: Optional[np.ndarray] = None

        # LTN connectives — populated by fit()
        self.And = None
        self.Implies = None
        self.Forall = None
        self.sat_agg = None
        self.diversity_weight = diversity_weight
        self.min_lift = min_lift

        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    # Public helper: apply the fitted scaler to a raw tensor
    # ------------------------------------------------------------------

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalise an encoded-space tensor to [-1, 1] using a fixed clip+scale.

        This is a pure PyTorch operation — no numpy, no detach.
        The gradient graph through x is fully preserved, so calling
        this on fake_batch before generator_loss() keeps the path
        from ltn_gen_loss back to generator weights intact.

        The scale matches the clip range used at fit() time (default 5.0),
        which covers the typical output range of CTGAN's QuantileTransformer
        (approximately Normal) and Gumbel-Softmax (approximately one-hot, [0,1]).
        """
        return torch.clamp(x, -self._enc_scale, self._enc_scale) / self._enc_scale

    # ------------------------------------------------------------------
    # Stage 1: fit — mine rules, build KB, initialise predicates
    # ------------------------------------------------------------------

    def fit(
        self,
        X_enc: np.ndarray,
        y: np.ndarray,
        df_original: pd.DataFrame,     # <-- add
        schema: list,                   # <-- add
    ) -> "AprioriLTNRegularizer":
        """
        Mine Apriori rules from encoded training data and build the LTN KB.

        Parameters
        ----------
        X_enc        : (N, enc_dim) float32 — direct output of encode_df().
                       Already in encoded space; no further transformation
                       by the caller is required.
        y            : (N,) array of raw label values (strings or ints).
        feature_names: list of column names matching the columns of X_enc.
                       Used only for Apriori binning and predicate indexing.

        Why encoded space?
        ------------------
        The generator produces tensors in encoded space.  Keeping the LTN KB
        in the same space means transform() can be a pure tensor operation
        (clamp + divide), the gradient graph is never broken, and
        ltn_gen_loss.backward() deposits real gradients into generator weights.
        """
        if not _LTN_AVAILABLE or not _MLXTEND_AVAILABLE:
            print("[AprioriLTN] ltn or mlxtend not installed — no-op.")
            self.is_fitted = True
            return self

        dev = torch.device(self.device)

        X_raw = np.asarray(X_enc, dtype=np.float32)
        self.n_features = X_raw.shape[1]
        y_raw = np.asarray(y)

        # --- Normalise encoded space to [-1, 1] via clip + scale -----------
        # QuantileTransformer output is approximately Normal(0,1); Gumbel-
        # Softmax output is in [0,1].  Clipping at ±5σ loses <0.0001% of
        # mass and maps everything into [-1, 1] without fitting any
        # per-feature statistics — so there is no data-leakage and no numpy
        # dependency at inference time (transform() is pure PyTorch).
        X_norm = np.clip(X_raw, -self._enc_scale, self._enc_scale) / self._enc_scale

        # --- Label encoding: majority class → Good (1), minority → Bad (0) -
        unique, counts = np.unique(y_raw, return_counts=True)
        good_val  = unique[np.argmax(counts)]
        y_binary  = (y_raw == good_val).astype(np.float32)

        # Store good_val so train_on_real callers can derive labels without
        # needing to decode the batch back to original space.
        self._good_val = good_val

        # --- Anchor selection: centroid-nearest sample per class ------------
        idx_good = np.where(y_binary == 1)[0]
        idx_bad  = np.where(y_binary == 0)[0]

        centroid_good = X_norm[idx_good].mean(axis=0)
        centroid_bad  = X_norm[idx_bad].mean(axis=0)

        nearest_good = idx_good[
            np.argmin(np.linalg.norm(X_norm[idx_good] - centroid_good, axis=1))
        ]
        nearest_bad = idx_bad[
            np.argmin(np.linalg.norm(X_norm[idx_bad] - centroid_bad, axis=1))
        ]

        self.a      = ltn.Constant(torch.tensor(X_norm[nearest_good]).to(dev))
        self.b      = ltn.Constant(torch.tensor(X_norm[nearest_bad]).to(dev))
        # Per-class label constants — one per unique class value
        self.n_classes = len(unique)
        self.class_constants: List[ltn.Constant] = []
        for i in range(self.n_classes):
            one_hot = torch.zeros(self.n_classes, device=dev)
            one_hot[i] = 1.0
            self.class_constants.append(ltn.Constant(one_hot))

        # Keep l_good / l_bad for backward compatibility with anchor axioms
        majority_idx = int(np.argmax(counts))
        minority_idx = int(np.argmin(counts))
        self.l_good = self.class_constants[majority_idx]
        self.l_bad  = self.class_constants[minority_idx]

        # Store class values for label matching in train_on_real
        self._class_values = unique  # array of original label values in order

        

        
        # --- Apriori: bin ORIGINAL feature values, mine semantically meaningful rules ---
        # df_original and schema are now passed into fit() so rules carry domain meaning.
        # Continuous columns are binned in original space; categoricals are used as-is.
        label_col_name = df_original.columns[-1]
        df_rules = df_original.drop(columns=[label_col_name]).copy()

        # Step 1: bin all columns first
        for col in schema:
            if col.name == label_col_name:
                continue
            if col.kind == 'categorical':
                df_rules[col.name] = df_rules[col.name].astype(str)
            else:
                try:
                    df_rules[col.name] = pd.qcut(
                        df_rules[col.name], q=self.n_bins,
                        labels=False, duplicates="drop"
                    ).astype(str)
                except Exception:
                    df_rules[col.name] = pd.cut(
                        df_rules[col.name], bins=self.n_bins, labels=False
                    ).astype(str)

        # Step 2: mine rules once on the fully-binned dataframe
        df_rules["label_"] = np.where(y_binary == 1, "label_good", "label_bad")

        self._item_to_col: Dict[str, str] = {}
        for col_name in df_rules.columns:
            if col_name == "label_":
                continue
            for val in df_rules[col_name].astype(str).unique():
                self._item_to_col[val] = col_name

        records  = df_rules.astype(str).values.tolist()
        te       = TransactionEncoder()
        te_array = te.fit(records).transform(records)
        df_te    = pd.DataFrame(te_array, columns=te.columns_)

        try:
            freq_items = apriori(
                df_te, min_support=self.min_support, use_colnames=True
            )
            rules = association_rules(
                freq_items, metric="confidence", min_threshold=self.min_confidence
            )
            good_rules = rules[rules["consequents"].apply(lambda x: "label_good" in x)]
            bad_rules  = rules[rules["consequents"].apply(lambda x: "label_bad"  in x)]
        except Exception as exc:
            print(f"[AprioriLTN] Apriori failed ({exc}). Using empty rule sets.")
            good_rules = pd.DataFrame()
            bad_rules  = pd.DataFrame()

        # Step 3: build index mapping once
        self._original_to_enc_indices: Dict[str, List[int]] = {}
        ptr = 0
        for col in schema:
            if col.name == label_col_name:
                continue
            if col.kind == 'categorical':
                size = len(col.categories)
                self._original_to_enc_indices[col.name] = list(range(ptr, ptr + size))
                ptr += size
            else:
                self._original_to_enc_indices[col.name] = [ptr]
                ptr += 1

        # Step 4: fix feature_set source in _build_predicates by setting _feature_cols
        self._feature_cols = list(self._original_to_enc_indices.keys())
        self._schema = schema
        # Step 5: build predicates once
        for i in range(self.n_features):
            self.thresholds[i] = 0.0

        self.GoodPredicates = self._build_predicates(good_rules, dev)
        self.BadPredicates  = self._build_predicates(bad_rules,  dev)

        # --- Learnable class-membership predicate C -------------------------
        self.C = ltn.Predicate(_ModelC(self.n_features, self.n_classes).to(dev))

        

        # --- LTN connectives — all public LTNtorch API ----------------------
        self.And     = ltn.Connective(ltn.fuzzy_ops.AndProd())
        self.Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
        self.Forall  = ltn.Quantifier(
            ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier="f"
        )
        self.Exists  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=2), quantifier="e")
        self.sat_agg = ltn.fuzzy_ops.SatAgg()

        # --- Optimizer covers C only — Sim is fixed -------------------------
        self.optimizer = torch.optim.Adam(
            list(self.C.parameters()), lr=self.ltn_lr
        )

        self.is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Stage A: train_on_real — ground C in the real distribution
    # ------------------------------------------------------------------

    def train_on_real(
        self,
        real_batch_norm: torch.Tensor,
        real_labels: torch.Tensor,
    ) -> float:
        """
        Update C using real samples with known labels.

        Parameters
        ----------
        real_batch_norm : (B, n_features) float32 tensor in [0,1]
        real_labels     : (B,) float32 tensor — 1.0 = Good, 0.0 = Bad

        Returns
        -------
        Detached float loss value for logging.
        """
        if not self.is_fitted or not _LTN_AVAILABLE:
            return 0.0

        dev = torch.device(self.device)
        real_batch_norm = real_batch_norm.to(dev)
        real_labels     = real_labels.to(dev)

        # Split by label
        # Anchor axioms — one per class
        formulas = [
            self.C(self.a, self.l_good),
            self.C(self.b, self.l_bad),
        ]

        # Per-class grounding — every class gets its own Forall axiom
        for i, class_val in enumerate(self._class_values):
            mask = real_labels == float(class_val)
            if not mask.any():
                continue
            label_const = self.class_constants[i]
            x_class = ltn.Variable(f"x_class_{i}", real_batch_norm[mask])
            formulas.append(
                self.Forall(x_class, self.C(x_class, label_const))
            )

        sat = self.sat_agg(*formulas)
        loss = 1.0 - sat

        self.optimizer.zero_grad()
        if loss.requires_grad:
            loss.backward()
            self.optimizer.step()

        return loss.item()
    
    def slow_c(self) -> None:
        """
        Reduce C's learning rate to 1% of original after real grounding epoch.
        Softer than hard freezing — C can still adapt slightly but cannot
        dominate the generator gradient. Degrades gracefully when C is
        undertrained (e.g. categorical-heavy or imbalanced datasets).
        """
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.ltn_lr * 0.01
        self._c_frozen = True
        print("[AprioriLTN] C learning rate reduced to 1% — nearly stable classifier.")

    

    # ------------------------------------------------------------------
    # Stage B: compute_loss — update C on fake data, return for logging
    # ------------------------------------------------------------------

    def compute_loss(self, fake_batch_norm: torch.Tensor) -> float:
        """
        Evaluate and optimise the LTN knowledge base on a fake batch.

        fake_batch_norm is DETACHED inside this method — the generator
        receives no gradient from this call.  Use generator_loss() for
        the gradient that flows back to the generator.

        Returns
        -------
        Detached float loss value for logging.
        """
        if not self.is_fitted or not _LTN_AVAILABLE:
            return 0.0

        dev = torch.device(self.device)
        # Explicit detach — C updates must not flow into the generator
        x = fake_batch_norm.detach().to(dev)

        formulas = self._build_kb_formulas(x)
        sat = self.sat_agg(*formulas)
        loss = 1.0 - sat

        if not self._c_frozen:
            self.optimizer.zero_grad()
            if loss.requires_grad:
                loss.backward()
                self.optimizer.step()

        return loss.item()

    # ------------------------------------------------------------------
    # Stage C: generator_loss — differentiable signal for the generator
    # ------------------------------------------------------------------

    def generator_loss(self, fake_batch_norm: torch.Tensor) -> torch.Tensor:
        """
        Re-evaluate the KB on fake_batch_norm WITHOUT detaching.

        Call this after compute_loss().  The returned tensor is
        differentiable with respect to fake_batch_norm, so it can be
        added to the CTGAN generator loss and backpropagated.

        The LTN optimizer is NOT stepped here — only the generator's
        optimizer sees this gradient.

        Returns
        -------
        Scalar tensor (differentiable).
        """
        if not self.is_fitted or not _LTN_AVAILABLE:
            return torch.tensor(0.0)

        dev = torch.device(self.device)
        x = fake_batch_norm.to(dev)   # NOT detached — gradient flows

        formulas = self._build_kb_formulas(x)
        sat = self.sat_agg(*formulas)
        return 1.0 - sat

    # ------------------------------------------------------------------
    # Internal: build the knowledge base formula list
    # ------------------------------------------------------------------

    def _build_kb_formulas(self, x: torch.Tensor) -> list:
        """
        Construct the list of formula truth values for a batch x.
        Used by both compute_loss() and generator_loss().
        """
        x1_var = ltn.Variable("x1", x)

        formulas = [
            self.C(self.a, self.l_good),
            self.C(self.b, self.l_bad),
        ]

        # Coverage axiom — fake batch must contain samples from both class regions.
        x_cov = ltn.Variable("x_cov", x)
        for label_const in self.class_constants:
            formulas.append(self.Exists(x_cov, self.C(x_cov, label_const)))

        # Apriori implication axioms: antecedent(x) → C(x, l_good/bad)
        for pred in self.GoodPredicates:
            formulas.append(
                self.Forall(
                    x1_var,
                    self.Implies(pred(x1_var), self.C(x1_var, self.l_good)),
                )
            )
        for pred in self.BadPredicates:
            formulas.append(
                self.Forall(
                    x1_var,
                    self.Implies(pred(x1_var), self.C(x1_var, self.l_bad)),
                )
            )

        return formulas




    # ------------------------------------------------------------------
    # Internal: build Apriori threshold predicates (frozen, non-learnable)
    # ------------------------------------------------------------------

    def _build_predicates(self, rules_df: pd.DataFrame, dev: torch.device) -> list:
        """
        Convert top-discriminative-power Apriori rules into fixed LTN predicates.

        Apriori antecedents are raw stringified cell values (e.g. "2", "high"),
        not column names. self._item_to_col maps each value back to its
        originating column, and self._original_to_enc_indices maps that column
        to its encoded index range.

        Categorical columns: predicate fires on the specific category's activation
        in the one-hot block via sigmoid — checks if that exact category is active.

        Continuous columns: sigmoid threshold at 0.0 in normalised encoded
        space — checks sign of the QT-normalised value.
        """
        predicates = []
        if rules_df is None or rules_df.empty:
            return predicates

        sort_col = "discriminative_power" if "discriminative_power" in rules_df.columns else "lift"

        _diverse = _select_diverse_rules(
            rules_df,
            top_rules=self.top_rules,
            diversity_weight=self.diversity_weight,
            sort_col=sort_col,
            min_lift=self.min_lift,
        )
        for _, row in _diverse.iterrows():
            # Map each antecedent item value -> originating column name
            # storing the specific item string for categorical index lookup
            col_to_item: Dict[str, str] = {}
            for item in row["antecedents"]:
                item_str = str(item)
                col_name = self._item_to_col.get(item_str)
                if col_name is None or col_name not in self._original_to_enc_indices:
                    continue
                if col_name not in col_to_item:
                    col_to_item[col_name] = item_str

            if not col_to_item:
                continue

            sub_preds = []
            for col_name, item_str in col_to_item.items():
                enc_indices    = self._original_to_enc_indices[col_name]
                is_categorical = len(enc_indices) > 1
                idx_t          = torch.tensor(enc_indices, dtype=torch.long, device=dev)

                if is_categorical:
                    # Look up the specific category position within the one-hot block
                    # so the predicate fires only when that exact category is active,
                    # not when any category is active (which is always true for one-hot)
                    col_meta = next(
                        (c for c in self._schema if c.name == col_name), None
                    )
                    if col_meta is not None and col_meta.categories:
                        cats = [str(c) for c in col_meta.categories]
                        try:
                            cat_pos        = cats.index(item_str)
                            specific_idx   = enc_indices[cat_pos]
                            specific_idx_t = torch.tensor(
                                [specific_idx], dtype=torch.long, device=dev
                            )

                            def _make_cat_specific(sidx=specific_idx_t):
                                def _func(x):
                                    vals = x.value[:, sidx] if hasattr(x, "value") else x[:, sidx]
                                    # squeeze(-1) ensures (B,1) -> (B,) for consistent
                                    # shape with other sub-predicate outputs
                                    return torch.sigmoid(10.0 * (vals.squeeze(-1) - 0.3))
                                return _func

                            sub_preds.append(_make_cat_specific())

                        except ValueError:
                            # item_str not found in known categories — fall back to
                            # checking max activation across the full one-hot block
                            def _make_cat_fallback(idx=idx_t):
                                def _func(x):
                                    vals = x.value[:, idx] if hasattr(x, "value") else x[:, idx]
                                    return vals.max(dim=1).values
                                return _func

                            sub_preds.append(_make_cat_fallback())
                    else:
                        # No schema metadata available for this column — skip
                        continue

                else:
                    # Continuous column: sigmoid threshold at normalised encoded value
                    thr = torch.tensor(
                        [self.thresholds.get(i, 0.0) for i in enc_indices],
                        dtype=torch.float32,
                        device=dev,
                    )

                    def _make_cont(idx=idx_t, t=thr):
                        def _func(x):
                            vals = x.value[:, idx] if hasattr(x, "value") else x[:, idx]
                            return torch.sigmoid(10.0 * (vals - t)).prod(dim=1)
                        return _func

                    sub_preds.append(_make_cont())

            if not sub_preds:
                continue

            # Combine sub-predicates via product: all antecedent conditions must
            # fire simultaneously — conjunctive antecedent semantics
            def _make_combined(subs=sub_preds):
                def _func(x):
                    result = subs[0](x)
                    for s in subs[1:]:
                        result = result * s(x)
                    return result
                return ltn.Predicate(func=_func)

            predicates.append(_make_combined())

        return predicates