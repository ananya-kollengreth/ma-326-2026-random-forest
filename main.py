from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from decision_tree.DecisionTree import DecisionTree
from random_forest.RandomForest import RandomForest
import numpy as np

# Lines 7 to 12 are directly from the UCI website
# fetch dataset
darwin = fetch_ucirepo(id=732)

# data (as pandas dataframes)
X = darwin.data.features
y = darwin.data.targets

X = X.drop(columns=['ID'])

# Split into training and testing (I took this from the AI summary when i search up how to do this)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Very default classifer
classiferSckit = RandomForestClassifier()
# Lots of restrictions
restrictedSckit = RandomForestClassifier(min_samples_split=50, max_depth=5, max_leaf_nodes=2)
classiferSckit.fit(X_train, np.ravel(y_train))
restrictedSckit.fit(X_train, np.ravel(y_train))
myClassifer = RandomForest(n_estimators=10)
myClassifer.fit(X_train.to_numpy(), np.ravel(y_train.to_numpy()))
print("Accuracy of my RandomForestClassifer is", myClassifer.score(X_test.to_numpy(), np.ravel(y_test.to_numpy())))
print("Accuracy of default sckit RandomForestClassifer is", classiferSckit.score(X_test, np.ravel(y_test)))
print("Accuracy of restricted sckit RandomForestClassifer is", restrictedSckit.score(X_test, np.ravel(y_test)))
print()

#Decision Tree classifer sckit learn
sckitDecisionTree = DecisionTreeClassifier()
sckitDecisionTree.fit(X_train, np.ravel(y_train))
print("Accuracy of sckit DecisionTreeClassifer is", sckitDecisionTree.score(X_test, np.ravel(y_test)))

myDecisionTree = DecisionTree()
myDecisionTree.fit(X_train.to_numpy(), np.ravel(y_train.to_numpy()))
print("Accuracy of my DecisionTreeClassifer is", myDecisionTree.score(X_test.to_numpy(), np.ravel(y_test.to_numpy())))