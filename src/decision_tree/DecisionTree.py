import numpy as np
import random
"""
Decision Tree Implementation for Random Forest

I will be using the CART algorithm in building the tree, only allowing binary splits.
"""
class DecisionTree:
    """
    Constructor for Decision Tree class
    """
    def __init__(self, max_features = None, max_depth = None ):
        self.max_features = max_features
        self.max_depth = max_depth
        self.__labels = None
        self.__root = None


    """
    Method builds decision tree given input data and labels 
    
    params: 
        x: numpy array of shape (n_samples, n_features)
        y: numpy array of shape (n_samples, )
    """
    def fit(self, x, y):
        self.__labels = np.unique(y)
        self.__root = self.__build_tree(x, y, depth = 0)

    """
    Method predicts labels for input data 

    params: 
        x: numpy array of shape (n_samples, n_features)
    return:
        numpy array of shape (n_samples, ) containing predicted labels
    """
    def predict(self, x):
        if not self.__root:
            return None
        y = []
        for i in range(x.shape[0]):
            y.append(self.__predict_one(x[i], self.__root))
        return np.array(y)

    """
    Method gives an accuracy score for the decision tree given test data. 
    
    params: 
        x: numpy array of shape (n_samples, n_features)
        y: numpy array of shape (n_samples, )
    return:
        accuracy score
    """
    def score(self, x, y):
        yPredict = self.predict(x)
        return np.mean(yPredict == y)

    """
    Returns prediction for 1 entry
    
    params: 
        x: numpy array of shape (1, n_features)
    return:
        label for x
    """
    def __predict_one(self, x, node):
       if node.classification is not None:
           return node.classification
       if x[node.feature] < node.split:
           return self.__predict_one(x, node.left)
       else:
           return self.__predict_one(x, node.right)

    """
    Builds the decision tree node by node, using CART algorithm 
    
    params: 
        x: numpy array of shape (n_samples, n_features)
        y: numpy array of shape (n_samples, )
    return:
        root node of decision tree
    """
    def __build_tree(self, x, y, depth):
        ginni = self.__gini_index(y)
        if (depth and self.max_depth and depth >= self.max_depth) or y.shape[0] <= 1 or ginni == 0:
            node = DecisionTreeNode(x, y, ginni, depth)
            node.classification = self.__majority_class(y)
            return node

        node = DecisionTreeNode(x, y, ginni, depth)
        best_feature, best_split, idx_left, idx_right, y_left, y_right = self.__best_split(x, y)

        #Next three lines are ai-generated based on a code review
        if best_feature is None:
            node.classification = self.__majority_class(y)
            return node

        node.feature = best_feature
        node.split = best_split

        node.left = self.__build_tree(x[idx_left], y_left, depth + 1) if len(idx_left) > 0 else None
        node.right = self.__build_tree(x[idx_right], y_right, depth + 1) if len(idx_right) > 0 else None

        return node


    """
    For given data X, y this method determines the best feature and split of the data, 
    abd returns the best feature, split, and indices of the left and right splits
    
    params: 
        x: numpy array of shape (n_samples, n_features)
        y: list of size n_samples
    return: 
        best_feature, best_split, idx_left, idx_right, y_left, y_right
    """
    def __best_split(self, x, y):
        features_considered = [x for x in range(x.shape[1])]
        if self.max_features == "sqrt":
            features_considered = random.sample(features_considered, int(np.sqrt(len(features_considered))))

        min_metric = float("inf")
        best_split = None
        best_feat = None
        best_idx_right = None
        best_idx_left = None
        best_y_right = None
        best_y_left = None


        for i in features_considered:
            split, metric, idx_left, idx_right, y_left, y_right = self.__best_split_feat(x[:, i], y)
            if metric < min_metric:
                best_split = split
                best_feat = i
                min_metric = metric
                best_idx_right = idx_right
                best_idx_left = idx_left
                best_y_right = y_right
                best_y_left = y_left

        return best_feat, best_split, best_idx_left, best_idx_right, np.array(best_y_left), np.array(best_y_right)
    """
    Determines the best split for a given feature 
    
    params: 
        xFeature: feature to split on
        y: labels 
    return: 
        split, giniIndex, idxLeft, idxRight, yLeft, yRight, ginniLeft, ginniRight
    """
    def __best_split_feat(self, x_feature, y):
        min_metric = float("inf")
        best_split = None
        best_idx_right = None
        best_idx_left = None
        best_y_left = None
        best_y_right = None
        for split in x_feature:
            #Initilze splits as empty
            idx_left = []
            idx_right = []
            y_left = []
            y_right = []
            #Split data
            for i in range(len(x_feature)):
                if x_feature[i] < split:
                    idx_left.append(i)
                    y_left.append(y[i])
                else:
                    idx_right.append(i)
                    y_right.append(y[i])
            if len(y_right) == 0 or len(y_left) == 0:
                continue
            left_gini = self.__gini_index(y_left)
            right_gini = self.__gini_index(y_right)

            metric = (len(idx_left) / len(x_feature)) *  left_gini + (len(idx_right) / len(x_feature)) * right_gini

            if metric < min_metric:
                min_metric = metric
                best_split = split
                best_idx_right = idx_right.copy()
                best_idx_left = idx_left.copy()
                best_y_right = y_right.copy()
                best_y_left = y_left.copy()



        return best_split, min_metric, best_idx_left, best_idx_right, best_y_left, best_y_right


    """
    Calculates giniIndex for a certain feature and split
   
    params: 
        xFeature: feature to split on 
        y: labels 
        split: the value to split on 
    return 
        giniIndex
    """
    def __gini_index(self, y_split):
        if len(y_split) == 0:
            return 1000000
        categories = dict.fromkeys(self.__labels, 0)
        for label in y_split:
           categories[label] += 1
        gini = 1
        for total in categories.values():
            gini -= (total/len(y_split))**2
        return gini

    def __majority_class(self, y):
        categories = dict.fromkeys(self.__labels, 0)
        for label in y:
           categories[label] += 1

        classification = max(categories, key=categories.get)

        return classification


class DecisionTreeNode:
    def __init__(self, x, y, gini,  depth, feature=None, split =None):
        self.x = x
        self.y = y
        self.gini = gini
        self.depth = depth
        self.left = None
        self.right= None
        self.feature = feature
        self.split = split
        self.classification = None


