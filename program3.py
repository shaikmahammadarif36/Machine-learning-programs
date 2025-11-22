import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
iris=load_iris()
x=iris.data
y=iris.target
df=pd.DataFrame(x,columns=iris.feature_names)
print("Original Dataset Shape:",df.shape)
scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)
pca=PCA(n_components=2)
x_pca=pca.fit_transform(x_scaled)
print("Reduced Dataset Shape(after PCA):",x_pca.shape)
print("\nExplained Variance ratio:",pca.explained_variance_ratio_)
plt.figure(figsize=(8,6))
plt.scatter(x_pca[:,0], x_pca[:,1], c=y, cmap="viridis", edgecolor="k", s=80)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Iris Dataset (Dimensionality Reduction)")
plt.colorbar(label="Target classes")
plt.show()
