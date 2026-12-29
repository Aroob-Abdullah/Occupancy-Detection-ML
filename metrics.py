"""Accuracy and macro F1, computed from the confusion matrix."""
import numpy as np


def confusion_matrix(y_true, y_pred, n_classes=2):
    """Rows are the true class, columns are the predicted class."""
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def accuracy(matrix):
    return np.trace(matrix) / matrix.sum()


def macro_f1(matrix):
    """Average F1 over the classes, so the rare class counts as much as the common one."""
    correct = np.diag(matrix)
    # F1 = 2 * correct / (times predicted + times it really occurred)
    total = matrix.sum(axis=0) + matrix.sum(axis=1)
    return np.mean(np.divide(2 * correct, total, out=np.zeros(len(matrix)), where=total > 0))
