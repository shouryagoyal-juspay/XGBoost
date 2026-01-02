import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def make_bins(feature_values, n_bins): #gives quantiles on which we will split
    return np.quantile(
        feature_values,
        q=np.linspace(0, 1, n_bins + 1)[1:-1]
    ) 

def bin_indices(feature_column, bin_edges): #gives array telling which sample beongs to which bin
    return np.searchsorted(bin_edges, feature_column, side="right")

def build_histogram(feature_column, g, h, bin_edges):
    n_bins = len(bin_edges) + 1
    G_hist = np.zeros(n_bins)
    H_hist = np.zeros(n_bins)

    bins = bin_indices(feature_column, bin_edges)

    for i, b in enumerate(bins):
        G_hist[b] += g[i]
        H_hist[b] += h[i]

    return G_hist, H_hist


def best_split_from_hist(G_hist, H_hist, lambda_, min_child_weight):
    G_total = G_hist.sum()
    H_total = H_hist.sum()

    G_left, H_left = 0.0, 0.0
    best_gain = -np.inf
    best_bin = None

    for i in range(len(G_hist) - 1):
        G_left += G_hist[i]
        H_left += H_hist[i]

        G_right = G_total - G_left
        H_right = H_total - H_left

        if H_left < min_child_weight or H_right < min_child_weight:
            continue

        gain = (
            (G_left ** 2) / (H_left + lambda_) +
            (G_right ** 2) / (H_right + lambda_) -
            (G_total ** 2) / (H_total + lambda_)
        )

        if gain > best_gain:
            best_gain = gain
            best_bin = i

    return best_gain, best_bin

def subtract_histograms(parent_hist, child_hist):
    G_p, H_p = parent_hist
    G_c, H_c = child_hist
    return G_p - G_c, H_p - H_c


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


def build_tree(X, g, h, depth, max_depth, lambda_, gamma, min_child_weight, parent_hists=None):
    if depth == max_depth or X.shape[0] <= 1:
        G, H = g.sum(), h.sum()
        return TreeNode(value=-G / (H + lambda_))

    best_gain = -np.inf
    best_feature = None
    best_threshold = None

    n_samples, n_features = X.shape
    node_hists = {}

    if parent_hists is None:
        # root: build all histograms from data
        for feature in range(X.shape[1]):
            bin_edges = make_bins(X[:, feature], n_bins=16)
            G_hist, H_hist = build_histogram(X[:, feature], g, h, bin_edges)
            node_hists[feature] = (bin_edges, G_hist, H_hist)
    else:
        node_hists = parent_hists

    best_gain = -np.inf
    best_feature = None
    best_threshold = None
    best_bin = None

    for feature, (bin_edges, G_hist, H_hist) in node_hists.items():
        gain, b = best_split_from_hist(
            G_hist, H_hist, lambda_, min_child_weight
        )
        if b is None:
            continue

        if gain > best_gain:
            best_gain = gain
            best_feature = feature
            best_threshold = bin_edges[b]
            best_bin = b


    if best_feature is None or best_gain <= gamma:
        G, H = g.sum(), h.sum()
        return TreeNode(value=-G / (H + lambda_))

    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask

    if left_mask.sum() <= right_mask.sum():
        build_left = True
    else:
        build_left = False

    left_hists = {}
    right_hists = {}

    for feature in range(X.shape[1]):
        bin_edges, G_parent, H_parent = node_hists[feature]

        if build_left:
            G_l, H_l = build_histogram(
                X[left_mask, feature],
                g[left_mask],
                h[left_mask],
                bin_edges
            )
            G_r, H_r = subtract_histograms(
                (G_parent, H_parent), (G_l, H_l)
            )
        else:
            G_r, H_r = build_histogram(
                X[right_mask, feature],
                g[right_mask],
                h[right_mask],
                bin_edges
            )
            G_l, H_l = subtract_histograms(
                (G_parent, H_parent), (G_r, H_r)
            )

        left_hists[feature] = (bin_edges, G_l, H_l)
        right_hists[feature] = (bin_edges, G_r, H_r)


    left = build_tree(
        X[left_mask], g[left_mask], h[left_mask],
        depth + 1, max_depth, lambda_, gamma, min_child_weight, left_hists
    )

    right = build_tree(
        X[right_mask], g[right_mask], h[right_mask],
        depth + 1, max_depth, lambda_, gamma, min_child_weight, right_hists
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
        self.lambda_ = lambda_
        self.gamma = gamma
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
