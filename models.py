import numpy as np


class DecisionTreeClassifier:
    def __init__(self, max_depth=8, min_samples_split=2, max_features=None, seed=0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed

    # Calculate entropy
    @staticmethod
    def entropy(y):
        """Shannon entropy in bits: H(y) = -sum_k p_k * log2(p_k). Empty set -> 0.0."""
        y = np.asarray(y)
        if y.size == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()  # only classes present, so p > 0 (no log2(0))
        return float(-np.sum(p * np.log2(p)))

    # Calculate information gain
    @classmethod
    def information_gain(cls, y, values, threshold):
        """Gain = H(parent) - [ |L|/n * H(L) + |R|/n * H(R) ].

        L holds the values <= threshold and R the values > threshold."""
        y = np.asarray(y)
        values = np.asarray(values)
        mask = values <= threshold
        left, right = y[mask], y[~mask]
        if len(left) == 0 or len(right) == 0:  # useless split -> no gain
            return 0.0
        n = len(y)
        weighted = (len(left) / n) * cls.entropy(left) + (len(right) / n) * cls.entropy(right)
        return float(cls.entropy(y) - weighted)

    # Find the best threshold for a feature
    def _best_split_for_feature(self, x, y):
        """Try a threshold between every pair of consecutive distinct values of ONE feature and
        return (best_gain, best_threshold), or None if the feature is constant."""
        values = np.unique(x)  # sorted distinct values
        if len(values) < 2:
            return None
        thresholds = (values[:-1] + values[1:]) / 2.0  # midpoints = candidate thresholds
        gains = [self.information_gain(y, x, t) for t in thresholds]
        j = int(np.argmax(gains))  # first best -> deterministic
        return gains[j], float(thresholds[j])

    # Choose how many features to use
    def _n_features_to_try(self):
        d, mf = self.n_features_in_, self.max_features
        if mf is None:
            return d  # use all features
        if mf == 'sqrt':
            return max(1, int(np.sqrt(d)))
        if mf == 'log2':
            return max(1, int(np.log2(d)))
        if isinstance(mf, float):
            return min(d, max(1, int(mf * d)))  # fraction of the features
        return min(d, max(1, int(mf)))  # an explicit integer

    # Create a leaf node
    def _leaf(self, y_idx):
        counts = np.bincount(y_idx, minlength=len(self.classes_)).astype(float)
        return {'leaf': True, 'proba': counts / counts.sum(), 'n': len(y_idx)}

    # Build the tree
    def _build(self, X, y_idx, depth):
        n = len(y_idx)
        # Stop if the node is pure or the limits are reached
        if depth >= self.max_depth or n < self.min_samples_split or len(np.unique(y_idx)) == 1:
            return self._leaf(y_idx)
        # Choose features to check
        features = self._rng.permutation(self.n_features_in_)[:self._n_features_to_try()]
        best = None  # (gain, feature, threshold)
        for f in features:
            res = self._best_split_for_feature(X[:, f], y_idx)
            if res is not None and (best is None or res[0] > best[0]):
                best = (res[0], int(f), res[1])
        # Stop if no useful split is found
        if best is None or best[0] <= 0:  # no usable split / no gain -> leaf
            return self._leaf(y_idx)
        gain, f, thr = best
        mask = X[:, f] <= thr
        # Update feature importance
        self._importance[f] += (n / self._n_total) * gain
        return {'leaf': False, 'feature': f, 'threshold': thr, 'n': n,
                'left': self._build(X[mask], y_idx[mask], depth + 1),
                'right': self._build(X[~mask], y_idx[~mask], depth + 1)}

    # Train the tree (public API)
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
            raise ValueError('X must be 2-D (n_samples, n_features) with the same length as y.')
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self._rng = np.random.default_rng(self.seed)
        self._importance = np.zeros(self.n_features_in_)
        self._n_total = len(y)
        self.root_ = self._build(X, y_idx, 0)
        total = self._importance.sum()
        self.feature_importances_ = self._importance / total if total > 0 else np.zeros(self.n_features_in_)
        return self

    # Predict probabilities
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        out = np.zeros((len(X), len(self.classes_)))
        for i, row in enumerate(X):
            node = self.root_
            while not node['leaf']:
                node = node['left'] if row[node['feature']] <= node['threshold'] else node['right']
            out[i] = node['proba']  # class frequencies in the leaf, columns follow self.classes_
        return out

    # Predict class labels
    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]   # ties -> lowest class label


class RandomForestClassifier:
    def __init__(self, n_estimators=21, max_depth=8, min_samples_split=2, max_features=None, seed=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.seed)
        mf = self.max_features if self.max_features is not None else 'sqrt'   # random feature subset at every split
        n = len(y)
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, n)  # bootstrap: n rows with replacement
            tree = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                                          max_features=mf, seed=int(rng.integers(1_000_000)))
            self.trees.append(tree.fit(X[idx], y[idx]))
        imp = np.mean([t.feature_importances_ for t in self.trees], axis=0)
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = np.zeros((len(X), len(self.classes_)))
        for tree in self.trees:
            cols = np.searchsorted(self.classes_, tree.classes_)  # align each tree's classes with the forest's
            out[:, cols] += tree.predict_proba(X)
        return out / len(self.trees)

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        votes = np.zeros((len(X), len(self.classes_)), dtype=int)
        for tree in self.trees:
            votes[np.arange(len(X)), np.searchsorted(self.classes_, tree.predict(X))] += 1
        return self.classes_[np.argmax(votes, axis=1)]  # majority vote; ties -> lowest class label


class SimpleRNNClassifier:
    def __init__(self, input_size, hidden_size, n_classes, seed=0):
        rng = np.random.default_rng(seed)
        self.n_classes = n_classes
        self.Wx = rng.normal(0, .18, (input_size, hidden_size))
        self.Wh = rng.normal(0, .18, (hidden_size, hidden_size))
        self.bh = np.zeros(hidden_size)
        self.Wy = rng.normal(0, .18, (hidden_size, n_classes))
        self.by = np.zeros(n_classes)
        self.loss_history = []

    @staticmethod
    def _softmax(logits):
        shifted = logits - np.max(logits)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals)

    def _forward(self, seq):
        # seq shape: (T, input_size)
        seq = np.asarray(seq, dtype=np.float64)
        T = seq.shape[0]
        H = self.Wh.shape[0]

        h_prev = np.zeros(H, dtype=np.float64)
        hs = [h_prev]  # hs[0] = h_0, hs[t+1] = h_{t+1}
        z_tanh = []

        for t in range(T):
            pre_h = seq[t] @ self.Wx + h_prev @ self.Wh + self.bh
            h_curr = np.tanh(pre_h)
            hs.append(h_curr)
            z_tanh.append(h_curr)
            h_prev = h_curr

        logits = hs[-1] @ self.Wy + self.by
        probs = self._softmax(logits)
        cache = (seq, hs, z_tanh, probs)
        return probs, cache

    def _bptt(self, cache, y_idx, clip_norm=5.0):
        seq, hs, z_tanh, probs = cache
        T = seq.shape[0]

        dlogits = probs.copy()
        dlogits[y_idx] -= 1.0

        dWy = np.outer(hs[-1], dlogits)
        dby = dlogits.copy()

        dWx = np.zeros_like(self.Wx)
        dWh = np.zeros_like(self.Wh)
        dbh = np.zeros_like(self.bh)

        dh_next = dlogits @ self.Wy.T

        for t in reversed(range(T)):
            dtanh = 1.0 - (z_tanh[t] ** 2)
            dz = dh_next * dtanh

            dWx += np.outer(seq[t], dz)
            dWh += np.outer(hs[t], dz)
            dbh += dz

            dh_next = dz @ self.Wh.T

        grads = {
            "Wx": dWx,
            "Wh": dWh,
            "bh": dbh,
            "Wy": dWy,
            "by": dby,
        }

        if clip_norm is not None and clip_norm > 0:
            total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
            if total_norm > clip_norm:
                scale = clip_norm / (total_norm + 1e-12)
                for k in grads:
                    grads[k] *= scale

        return grads

    def fit(self, X, y, epochs=35, lr=.02):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64).reshape(-1)

        if X_arr.ndim != 3:
            raise ValueError('X must be 3-D (n_samples, n_steps, n_features).')

        n_samples = X_arr.shape[0]
        self.loss_history = []
        eps = 1e-12

        for _ in range(epochs):
            total_loss = 0.0
            for i in range(n_samples):
                probs, cache = self._forward(X_arr[i])
                target = int(y_arr[i])

                p_true = np.clip(probs[target], eps, 1.0)
                total_loss += -np.log(p_true)

                grads = self._bptt(cache, target, clip_norm=5.0)

                self.Wx -= lr * grads["Wx"]
                self.Wh -= lr * grads["Wh"]
                self.bh -= lr * grads["bh"]
                self.Wy -= lr * grads["Wy"]
                self.by -= lr * grads["by"]

            self.loss_history.append(total_loss / max(n_samples, 1))

        return self

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 3:
            raise ValueError('X must be 3-D (n_samples, n_steps, n_features).')

        all_probs = []
        for i in range(X_arr.shape[0]):
            probs, _ = self._forward(X_arr[i])
            all_probs.append(probs)
        return np.vstack(all_probs) if all_probs else np.empty((0, self.n_classes))

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
