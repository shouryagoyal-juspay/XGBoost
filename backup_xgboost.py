import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class TreeNode:
    def __init__(self, feature=None, threshold=None, value=None,
                 left=None, right=None):
        self.feature = feature
        self.threshold = threshold
        self.value = value
        self.left = left
        self.right = right

    def is_leaf(self):
        return self.value is not None


def build_tree(X, g, h, depth, max_depth, lambda_, gamma, min_child_weight):

        if depth == max_depth or X.shape[0] <= 1:
            G, H = g.sum(), h.sum()
            return TreeNode(value=-G / (H + lambda_))

        best_gain = -np.inf
        best_feature = None
        best_threshold = None
        best_masks = None

        n_samples, n_features = X.shape

        #trying all splits
        for feature in range(n_features):
            for threshold in np.unique(X[:, feature]):
                left_mask = X[:, feature] <= threshold #binary array
                right_mask = ~left_mask 

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                GL, HL = g[left_mask].sum(), h[left_mask].sum()
                GR, HR = g[right_mask].sum(), h[right_mask].sum()

                if HL < min_child_weight or HR < min_child_weight:
                    continue


                gain = 0.5 * (
                    (GL ** 2) / (HL + lambda_) +
                    (GR ** 2) / (HR + lambda_)
                )

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
                    best_masks = (left_mask, right_mask)

        if best_feature is None or best_gain <= gamma:
            G, H = g.sum(), h.sum()
            return TreeNode(value=-G / (H + lambda_))

        left = build_tree(
            X[best_masks[0]],
            g[best_masks[0]],
            h[best_masks[0]],
            depth + 1,
            max_depth, lambda_, gamma, min_child_weight
        )

        right = build_tree(
            X[best_masks[1]],
            g[best_masks[1]],
            h[best_masks[1]],
            depth + 1,
            max_depth, lambda_, gamma, min_child_weight
        )

        return TreeNode(
            feature=best_feature,
            threshold=best_threshold,
            left=left,
            right=right
        )


def predict_tree(node, x):
    if node.is_leaf():
        return node.value
    if x[node.feature] <= node.threshold:
        return predict_tree(node.left, x)
    else:
        return predict_tree(node.right, x)


class XGBoostLike:
    def __init__(self, n_estimators=10, learning_rate=0.1, max_depth=3, lambda_=1.0, gamma=0.0, min_child_weight=1.0):
        self.n_estimators = n_estimators
        self.lr = learning_rate
        self.max_depth = max_depth
        self.lambda_ = lambda_,
        self.gamma = gamma,
        self.min_child_weight = min_child_weight
        self.trees = []

    def fit(self, X, y):
        n_samples = X.shape[0]
        y_pred = np.zeros(n_samples)  # log-odds

        for _ in range(self.n_estimators):
            p = sigmoid(y_pred)

            # LOGISTIC LOSS GRADIENTS & HESSIANS
            scale_pos_weight = 0.025 * (y == 0).sum() / (y == 1).sum()
            weight = np.where(y == 1, scale_pos_weight, 1.0)
            g = (p - y)
            h = (p * (1 - p))

            g = weight * g
            h = weight * h

            tree = build_tree(X, g, h, 0, self.max_depth, self.lambda_, self.gamma, self.min_child_weight)
            self.trees.append(tree)

            for i in range(n_samples):
                y_pred[i] += self.lr * predict_tree(tree, X[i])

    def predict_proba(self, X):
        y_pred = np.zeros(X.shape[0])
        for tree in self.trees:
            for i in range(X.shape[0]):
                y_pred[i] += self.lr * predict_tree(tree, X[i])
        return sigmoid(y_pred)

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)
        return (probs > threshold).astype(int)
