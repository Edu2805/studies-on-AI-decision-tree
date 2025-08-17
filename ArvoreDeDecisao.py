import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.tree import export_graphviz
import graphviz

base = pd.read_csv("../Curso IA/CursoIA/CursoIA/3.Algoritmos de Machine Learning/insurance.csv", keep_default_na=False)
#print(base.head())

base = base.drop(columns=['Unnamed: 0'])
#print(base.head())

y = base.iloc[:,7].values
x = base.drop(base.columns[7], axis=1).values
#print(x)

labelencoder = LabelEncoder()
for i in range(x.shape[1]):
    if x[:,i].dtype == 'object':
        x[:,i] = labelencoder.fit_transform(x[:,i])

#print(x)

x_treinamento, x_teste, y_treinamento, y_teste = train_test_split(x, y, test_size=0.3, random_state=12)

modelo = DecisionTreeClassifier(random_state=1, max_depth=8, max_leaf_nodes=6)
modelo.fit(x_treinamento, y_treinamento)

dot_data = export_graphviz(modelo, out_file=None, filled=True, feature_names=base.columns[:-1], class_names=True, rounded=True)
graph = graphviz.Source(dot_data)
graph.render('decision_tree', format='png')
graph.view()