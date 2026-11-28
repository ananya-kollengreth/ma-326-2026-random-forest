from concurrent.futures import ThreadPoolExecutor

import numpy as np
from decision_tree.DecisionTree import DecisionTree
import random

"""
This is an implementation of a Random Forest classifier.

I added multithreading because this was running really slow without it. 
"""
class RandomForest:
    """
    Constructor for RandomForest
    """
    def __init__(self, n_estimators = 100, max_features = "sqrt", max_depth = None, sample_size = 1):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.sample_size = sample_size #For simplcity, I am having faith that this will be a float <=1
        self.estimators = [DecisionTree(max_features=self.max_features, max_depth=self.max_depth)] * self.n_estimators
        self.__labels = None

    """
    Given input data x and labels y, fit the random forest model.
    
    params: 
        x: numpy array of shape (n_samples, n_features)
        y: list of size n_samples 
    """
    def fit(self, x, y):
        self.__labels = np.unique(y)
        tree_idx = [x for x in range(self.n_estimators)]

        with ThreadPoolExecutor(max_workers= self.n_estimators // 2 + 1) as executor:
            # Submit two tasks to run in parallel
            executor.map(self.__fit_n, [x]*self.n_estimators, [y]*self.n_estimators, tree_idx)
        # for i in range(self.n_estimators):
        #     self.estimators.append(DecisionTree(max_features=self.max_features, max_depth=self.max_depth))
        #     sample_idx = [x for x in range(x.shape[0])]
        #     samples = int(len(sample_idx) * self.sample_size) if int(len(sample_idx) * self.sample_size)  > 0 else 1
        #     sample_idx = random.choices(sample_idx, k=samples) #After some research, it the standard for this stage is to sample with replacement, allowing duplicate data
        #     self.estimators[-1].fit(x[sample_idx], y[sample_idx])

    """
    Given input data x, predict the labels for the input data.

    params: 
        x: numpy array of shape (n_samples, n_features)
    returns: 
        y_prediction: list of size n_samples
    """
    def predict(self, x):
        y_prediction_mat = []
        for estimator in self.estimators:
            y_prediction_mat.append(estimator.predict(x))


        y_prediction = []
        for i in range(y_prediction_mat[0].shape[0]):
            categories = dict.fromkeys(self.__labels, 0)
            for j in range(len(y_prediction_mat)):
                categories[y_prediction_mat[j][i]] += 1
            y_prediction.append(max(categories, key=categories.get))

        return np.array(y_prediction)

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
    Worker thread method which fits the nth decision tree of the forest
    """
    def __fit_n(self, x, y, n):
        if n >= self.n_estimators:
            return
        self.estimators[n] = (DecisionTree(max_features=self.max_features, max_depth=self.max_depth))
        sample_idx = [x for x in range(x.shape[0])]
        samples = int(len(sample_idx) * self.sample_size) if int(len(sample_idx) * self.sample_size) > 0 else 1
        sample_idx = random.choices(sample_idx,
                                    k=samples)  # After some research, it the standard for this stage is to sample with replacement, allowing duplicate data
        self.estimators[n].fit(x[sample_idx], y[sample_idx])



