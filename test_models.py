"""Check the models against hand-worked values, scikit-learn and numerical gradients."""
import unittest

import numpy as np

from data import change_from_start, load_sequences, make_sequences
from metrics import accuracy, confusion_matrix, macro_f1
from models import DecisionTreeClassifier, RandomForestClassifier, SimpleRNNClassifier

try:
    from sklearn.ensemble import RandomForestClassifier as SklearnForest
    from sklearn.metrics import f1_score
    from sklearn.tree import DecisionTreeClassifier as SklearnTree
except ImportError:
    SklearnTree = None

needs_sklearn = unittest.skipIf(SklearnTree is None, "scikit-learn is not installed")


def flat(split):
    X, y = load_sequences(split)
    return X.reshape(len(X), -1), y


class TestTree(unittest.TestCase):
    def test_entropy_and_gain(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(DecisionTreeClassifier.entropy(y), 1.0)
        self.assertAlmostEqual(DecisionTreeClassifier.entropy(np.array([1, 1])), 0.0)
        self.assertAlmostEqual(DecisionTreeClassifier.information_gain(y, y, 0.5), 1.0)

    @needs_sklearn
    def test_first_split_matches_sklearn(self):
        X, y = flat("train")
        for column in range(X.shape[1]):
            ours = DecisionTreeClassifier(max_depth=1).fit(X[:, [column]], y).root_["threshold"]
            theirs = SklearnTree(criterion="entropy", max_depth=1).fit(X[:, [column]], y)
            self.assertAlmostEqual(ours, theirs.tree_.threshold[0], places=4)


class TestForest(unittest.TestCase):
    def test_same_seed_gives_same_forest(self):
        X, y = flat("train")
        a, b = (RandomForestClassifier(n_estimators=3, seed=3).fit(X[:300], y[:300])
                for _ in range(2))
        np.testing.assert_array_equal(a.predict(X), b.predict(X))

    @needs_sklearn
    def test_accuracy_is_close_to_sklearn(self):
        X, y = flat("train")
        X_test, y_test = flat("after")
        settings = dict(n_estimators=21, max_depth=8, min_samples_split=5)
        ours = RandomForestClassifier(**settings, seed=0).fit(X, y).predict(X_test)
        theirs = SklearnForest(**settings, criterion="entropy", random_state=0).fit(X, y)
        self.assertAlmostEqual(np.mean(ours == y_test), theirs.score(X_test, y_test), delta=0.05)


class TestRNN(unittest.TestCase):
    def test_gradients_match_numerical_ones(self):
        rng = np.random.default_rng(0)
        model = SimpleRNNClassifier(input_size=3, hidden_size=5, n_classes=2, seed=1)
        sequence, label = rng.normal(size=(6, 3)), 1

        def loss():
            return -np.log(model._forward(sequence)[0][label])

        _, cache = model._forward(sequence)
        gradients = model._bptt(cache, label, clip_norm=None)
        for name, gradient in gradients.items():
            weights = getattr(model, name)
            for i in np.ndindex(weights.shape):
                original, step = weights[i], 1e-5
                weights[i] = original + step
                up = loss()
                weights[i] = original - step
                down = loss()
                weights[i] = original
                self.assertAlmostEqual(gradient[i], (up - down) / (2 * step), places=7)

    def test_accepts_any_sequence_length(self):
        rng = np.random.default_rng(0)
        for steps in (1, 4, 9):
            X, y = rng.normal(size=(10, steps, 3)), rng.integers(0, 2, 10)
            model = SimpleRNNClassifier(3, 5, 2).fit(X, y, epochs=2)
            self.assertEqual(model.predict_proba(X).shape, (10, 2))

    def test_rejects_flattened_input(self):
        with self.assertRaises(ValueError):
            SimpleRNNClassifier(3, 5, 2).predict(np.zeros((10, 18)))


class TestDataAndMetrics(unittest.TestCase):
    def test_sequences_end_at_their_label(self):
        minutes = np.arange(60)
        X, y = make_sequences(minutes[:, None], minutes)
        np.testing.assert_array_equal(X[0, :, 0], [0, 5, 10, 15, 20, 25])
        np.testing.assert_array_equal(X[:, -1, 0], y)

    def test_change_from_start(self):
        X = np.array([[[400.0], [420.0], [390.0]]])
        np.testing.assert_array_equal(change_from_start(X)[0, :, 0], [20, -10])

    def test_metrics_by_hand(self):
        matrix = confusion_matrix(np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]))
        np.testing.assert_array_equal(matrix, [[2, 1], [0, 1]])
        self.assertAlmostEqual(accuracy(matrix), 0.75)
        self.assertAlmostEqual(macro_f1(matrix), (4 / 5 + 2 / 3) / 2)

    @needs_sklearn
    def test_macro_f1_matches_sklearn(self):
        rng = np.random.default_rng(0)
        y_true, y_pred = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
        self.assertAlmostEqual(macro_f1(confusion_matrix(y_true, y_pred)),
                               f1_score(y_true, y_pred, average="macro"))


if __name__ == "__main__":
    unittest.main()
