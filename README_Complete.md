# Principal Component Analysis (PCA) on Synthetic Correlated Data

## 📋 Project Overview

This repository contains a **complete, production-ready implementation** of Principal Component Analysis (PCA) applied to synthetic correlated data. The project bridges theoretical statistical knowledge with practical coding skills, demonstrating PCA as a fundamental dimensionality reduction technique in machine learning.

### Key Features
✅ **PCA Implementation from Scratch** - Pure NumPy implementation of core PCA algorithm  
✅ **Synthetic Data Generation** - Programmatically generated correlated features using SPD matrices  
✅ **Custom vs. Scikit-learn Comparison** - Side-by-side comparison proving implementation correctness  
✅ **Comprehensive Visualization** - 2D projections, scree plots, explained variance analysis  
✅ **Full Documentation** - Detailed report with mathematical explanations and interpretations  

---

## 📂 Project Structure

```
pca-project/
│
├── pca_project_complete.py          # Main project file (production-ready)
├── README.md                         # This file
│
├── outputs/
│   ├── pca_analysis_complete.png    # Main visualization (4 subplots)
│   ├── explained_variance_report.csv # All 12 components' variance
│   ├── comparison_metrics.csv        # Custom vs Sklearn comparison
│   ├── principal_components_matrix.csv # Eigenvector loadings
│   ├── sample_projections.csv       # 50 sample projected points
│   └── data_statistics.csv          # Dataset statistics
│
├── PCA_Project_Report.pdf           # Comprehensive 6-page report
└── sample_outputs/
    ├── scatter_custom_pca.png       # Custom PCA 2D projection
    ├── scatter_sklearn_pca.png      # Sklearn PCA 2D projection
    └── explained_variance_plot.png  # Cumulative variance plot
```

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install numpy pandas scikit-learn matplotlib
```

### Run the Project
```bash
python pca_project_complete.py
# OR on Windows:
py pca_project_complete.py
```

### Expected Output
```
======================================================================
PRINCIPAL COMPONENT ANALYSIS - SYNTHETIC DATA PROJECT
======================================================================

Step 1: Generating synthetic correlated data...
✓ Data shape: (500, 12)
...

Step 5: Creating visualizations...
✓ Saved: pca_analysis_complete.png
✓ Project execution complete!
```

---

## 📊 Key Results

### Comparison: Custom vs. Scikit-learn PCA

| Metric | Custom PCA | Sklearn PCA | Status |
|--------|-----------|-----------|--------|
| PC1 Explained Variance | 5.4182 | 5.4182 | ✓ Match |
| PC2 Explained Variance | 1.6983 | 1.6983 | ✓ Match |
| PC1 Variance Ratio | 0.4506 | 0.4506 | ✓ Match |
| PC2 Variance Ratio | 0.1412 | 0.1412 | ✓ Match |
| Component Correlation | 1.0 | 1.0 | ✓ Perfect |
| Projection Difference | 3.7e-14 | - | ✓ Precision Level |

### Variance Analysis

| Components | Cumulative Variance |
|-----------|-------------------|
| PC1 | 45.06% |
| PC1 + PC2 | **59.19%** |
| Top 3 | 70.06% |
| Top 5 | 84.49% |
| Top 7 | 92.71% |
| Top 9 | 98.08% |

---

## 🔬 Implementation Details

### Step 1: Custom PCA Class

The `MyPCA` class implements the standard PCA pipeline:

```python
class MyPCA:
    def fit(self, X):
        # 1. Center the data
        X_centered = X - np.mean(X, axis=0)
        
        # 2. Compute covariance matrix
        cov_mat = np.cov(X_centered, rowvar=False)
        
        # 3. Eigenvalue decomposition
        eigvals, eigvecs = np.linalg.eigh(cov_mat)
        
        # 4. Sort by descending eigenvalue
        idx = np.argsort(eigvals)[::-1]
        
        # 5-6. Store components and variance
        self.components_ = eigvecs[:, :k].T
        self.explained_variance_ratio_ = eigvals / np.sum(eigvals)
```

### Step 2: Data Generation

Synthetic data created with controlled correlations:

```python
# SPD covariance matrix ensures feature correlation
cov = make_spd_matrix(n_features=12, random_state=42)

# Multivariate normal distribution
X = np.random.multivariate_normal(mean, cov, size=500)

# Standardization: zero mean, unit variance
X = StandardScaler().fit_transform(X)
```

### Step 3: Mathematical Foundation

**Principal Component 1** captures the direction of maximum variance:
$$v_1 = \arg\max_{\|v\|=1} \text{Var}(Xv)$$

**Explained Variance Ratio** for each component:
$$\text{Ratio}_j = \frac{\lambda_j}{\sum_{i=1}^{d} \lambda_i}$$

**Data Projection** onto k components:
$$X_{\text{proj}} = X_{\text{centered}} \cdot W_k$$

---

## 📈 Visualizations

### 1. 2D Projections
- **Custom PCA**: Shows all 500 samples projected onto PC1 and PC2
- **Sklearn PCA**: Identical projection (validates implementation)
- **Interpretation**: Data structure preserved in 83% dimensionality reduction

### 2. Explained Variance Plot
- **Bar chart**: Individual component contributions
- **Line plot**: Cumulative variance with 90% threshold line
- **Key insight**: First 2 components capture 59% (good for visualization)

### 3. Comparison Metrics
- **Component correlation**: 1.0 (perfect match)
- **Projection accuracy**: 3.7e-14 (floating-point precision)
- **Status**: Implementation validated ✓

---

## 💡 Key Findings

### ✅ Implementation Success
- Custom PCA produces **identical results** to scikit-learn
- All mathematical steps correctly implemented
- Eigenvalues positive and properly normalized
- Components orthonormal and properly sorted

### ✅ Data Insights
- **First PC**: Captures 45.06% of variance (dominant)
- **Two PCs**: Capture 59.19% of variance combined
- **Effective reduction**: 12 → 2 dimensions (83.3% reduction)
- **Information retained**: Majority of variance in reduced space

### ✅ Practical Applications
| Use Case | Recommendation |
|----------|----------------|
| Data Visualization | 2-3 components |
| Feature Extraction | 5-7 components |
| High-retention preprocessing | 9-10 components |
| Computational efficiency | 2-5 components |

---

## 📊 Output Files

### CSV Reports
- **explained_variance_report.csv** - All 12 components with eigenvalues
- **comparison_metrics.csv** - Detailed custom vs sklearn comparison
- **principal_components_matrix.csv** - Eigenvector loadings for each feature
- **sample_projections.csv** - First 50 projected data points
- **data_statistics.csv** - Dataset summary statistics

### Visualizations
- **pca_analysis_complete.png** - 4-subplot comprehensive analysis
- Individual scatter plots and scree plots available

---

## 🎓 Educational Value

This project covers:

1. **Theory**: Covariance, eigendecomposition, variance explained
2. **Implementation**: NumPy linear algebra operations
3. **Validation**: Comparison with production-grade library
4. **Interpretation**: Practical insights from variance ratios
5. **Visualization**: Effective data presentation techniques

---

## 📝 Mathematical Formulas

### Covariance Matrix
$$\Sigma = \frac{1}{n-1}X_c^T X_c \quad \text{where} \quad X_c = X - \bar{X}$$

### Eigendecomposition
$$\Sigma = Q\Lambda Q^T \quad \text{where} \quad Q = [v_1, v_2, ..., v_d]$$

### Explained Variance Ratio
$$r_j = \frac{\lambda_j}{\sum_{i=1}^{d}\lambda_i} \quad \sum_{j=1}^{d}r_j = 1$$

### Projection to k-dimensions
$$X_{pca} = X_c W_k \quad \text{where} \quad W_k \in \mathbb{R}^{d \times k}$$

---

## 🔍 Validation Metrics

| Metric | Value | Interpretation |
|--------|-------|-----------------|
| Component Correlation | 1.0 | Perfect match between implementations |
| EV Ratio Difference | 0.0 | Identical variance explanations |
| Projection L2 Norm | 3.7e-14 | Within floating-point precision |
| Cumulative Variance (2 PCs) | 59.19% | Good balance between reduction and retention |

---

## 🛠️ Dependencies

```
numpy>=1.20.0          # Linear algebra operations
pandas>=1.3.0          # Data manipulation
scikit-learn>=0.24.0   # PCA comparison, data generation
matplotlib>=3.3.0      # Visualization
```

---

## 📚 References

1. **Jolliffe, I.T.** (2002). *Principal Component Analysis* (2nd ed.). Springer.
2. **Turk, M. & Pentland, A.** (1991). "Eigenfaces for recognition." *Journal of Cognitive Neuroscience*.
3. **Scikit-learn Documentation** - [PCA Module](https://scikit-learn.org/stable/modules/decomposition.html#pca)
4. **NumPy Linear Algebra** - [eigh Function](https://numpy.org/doc/stable/reference/routines.linalg.html)

---

## 🎯 Learning Outcomes

After completing this project, you will understand:

✓ How PCA works mathematically and algorithmically  
✓ Implementation of linear algebra operations in NumPy  
✓ Importance of data standardization in PCA  
✓ Interpretation of explained variance ratios  
✓ Trade-offs in dimensionality reduction  
✓ Validation techniques for algorithm implementation  

---

## 📞 Questions & Contributions

For questions about the implementation or suggestions for improvement:
1. Review the detailed PDF report
2. Check the inline code documentation
3. Examine the generated CSV reports for specific metrics

---

## 📄 License

This project is released under the **MIT License**. Free to use for educational and commercial purposes.

---

## ✨ Key Takeaways

| Aspect | Result |
|--------|--------|
| **Implementation** | ✓ Correct (matches scikit-learn) |
| **Data Quality** | ✓ Properly correlated and scaled |
| **Analysis** | ✓ Comprehensive comparison and visualization |
| **Documentation** | ✓ Detailed report with interpretations |
| **Reproducibility** | ✓ Fixed random seed (42) |
| **Production Ready** | ✓ Clean, well-commented code |

---

**Status**: ✅ **Project Complete** - All deliverables ready for GitHub!

Last Updated: November 21, 2025  
Version: 1.0
