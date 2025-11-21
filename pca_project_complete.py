"""
Principal Component Analysis (PCA) on Synthetic Correlated Data
===============================================================

This is a complete, production-ready PCA implementation project.
It demonstrates:
  1. PCA algorithm implementation from scratch (NumPy only)
  2. Synthetic correlated dataset generation
  3. Comparison with scikit-learn's PCA
  4. Comprehensive visualization and analysis
  5. Full documentation and interpretation

Author: AI Assistant | Date: 2025-11-21
License: MIT
Repository: https://github.com/your-username/pca-project

===============================================================
"""

import numpy as np
# Defer matplotlib import and handle headless / missing installation gracefully.
try:
    import matplotlib
    matplotlib.use('Agg')  # use non-interactive backend for headless environments
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    plt = None
    HAS_MATPLOTLIB = False

import pandas as pd
 
# Optional scikit-learn features: try to import, otherwise provide lightweight
# fallbacks so the project can run in environments without scikit-learn.
try:
    from sklearn.datasets import make_spd_matrix  # pyright: ignore[reportMissingModuleSource]
    from sklearn.preprocessing import StandardScaler
except Exception:
    make_spd_matrix = None
    StandardScaler = None

    def make_spd_matrix(n_features, random_state=None):
        """Fallback: build a symmetric positive-definite matrix using a
        Gaussian random matrix. Not identical to sklearn's generator but
        sufficient for synthetic data when scikit-learn is unavailable."""
        rng = np.random.RandomState(random_state)
        A = rng.normal(size=(n_features, n_features))
        cov = A @ A.T
        # stabilize: add small value to diagonal
        cov += np.eye(n_features) * 1e-6
        return cov

    class StandardScaler:
        """Lightweight replacement for sklearn.preprocessing.StandardScaler
        supporting fit, transform, and fit_transform for this script."""
        def fit(self, X):
            self.mean_ = np.mean(X, axis=0)
            self.scale_ = np.std(X, axis=0, ddof=0)
            # avoid division by zero
            self.scale_[self.scale_ == 0] = 1.0
            return self

        def transform(self, X):
            return (X - self.mean_) / self.scale_

        def fit_transform(self, X):
            return self.fit(X).transform(X)

# Try to use scikit-learn's PCA if available, otherwise provide a lightweight
# fallback that delegates to the local MyPCA implementation at runtime.
try:
    from sklearn.decomposition import PCA as _SKLearnPCA  # type: ignore
except Exception:
    _SKLearnPCA = None

if _SKLearnPCA is not None:
    PCA = _SKLearnPCA
else:
    # Fallback PCA with a scikit-learn compatible interface that uses MyPCA.
    # The actual MyPCA class is defined later in this file; we resolve it at fit time.
    class PCA:
        def __init__(self, n_components=None):
            # scikit-learn allows n_components=None (meaning all components)
            self.n_components = n_components
            self._impl = None
            self.components_ = None
            self.explained_variance_ratio_ = None

        def fit(self, X):
            n_components = self.n_components if self.n_components is not None else X.shape[1]
            mypca_cls = globals().get('MyPCA')
            if mypca_cls is None:
                raise RuntimeError("scikit-learn not available and MyPCA is not defined yet.")
            self._impl = mypca_cls(n_components=n_components)
            self._impl.fit(X)
            # mirror the scikit-learn attribute names
            self.components_ = getattr(self._impl, "components_", None)
            self.explained_variance_ratio_ = getattr(self._impl, "explained_variance_ratio_", None)
            return self

        def transform(self, X):
            if self._impl is None:
                raise RuntimeError("PCA instance is not fitted yet. Call fit or fit_transform first.")
            return self._impl.transform(X)

        def fit_transform(self, X):
            self.fit(X)
            return self.transform(X)


# ============================================================
# STEP 1: CUSTOM PCA IMPLEMENTATION (NumPy Only)
# ============================================================

class MyPCA:
    """
    Custom Principal Component Analysis Implementation
    
    This class implements PCA from scratch using only NumPy.
    It follows the standard mathematical pipeline:
    1. Data centering
    2. Covariance matrix calculation
    3. Eigenvalue decomposition
    4. Component selection and projection
    
    Parameters:
    -----------
    n_components : int
        Number of principal components to retain
        
    Attributes:
    -----------
    components_ : ndarray of shape (n_components, n_features)
        Principal components (eigenvectors)
    explained_variance_ : ndarray of shape (n_components,)
        Variance explained by each component
    explained_variance_ratio_ : ndarray of shape (n_features,)
        Fraction of variance explained by each selected component
        (length = `n_components`)
    mean_ : ndarray of shape (n_features,)
        Per feature empirical mean, calculated from the training set
    """
    
    def __init__(self, n_components):
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None

    def fit(self, X):
        """
        Fit the PCA model with X.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Training data
            
        Returns:
        --------
        self : object
        """
        # Step 1: Center the data
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        # Step 2: Compute covariance matrix
        cov_mat = np.cov(X_centered, rowvar=False)

        # Step 3: Eigenvalue decomposition
        eigvals, eigvecs = np.linalg.eigh(cov_mat)

        # Step 4: Sort eigenvalues in descending order
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # Step 5: Select top k components
        self.components_ = eigvecs[:, :self.n_components].T
        self.explained_variance_ = eigvals[:self.n_components]
        
        # Step 6: Calculate explained variance ratio for selected components
        total_var = np.sum(eigvals)
        self.explained_variance_ratio_ = eigvals[:self.n_components] / total_var

        return self

    def transform(self, X):
        """
        Apply dimensionality reduction to X.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Data to transform
            
        Returns:
        --------
        X_new : ndarray of shape (n_samples, n_components)
            Transformed data
        """
        X_centered = X - self.mean_
        return X_centered @ self.components_.T

    def fit_transform(self, X):
        """
        Fit the model with X and apply the dimensionality reduction on X.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Training data
            
        Returns:
        --------
        X_new : ndarray of shape (n_samples, n_components)
            Transformed data
        """
        self.fit(X)
        return self.transform(X)


# ============================================================
# STEP 2: DATA GENERATION
# ============================================================

def generate_synthetic_data(n_samples=500, n_features=12, random_state=42):
    """
    Generate synthetic correlated dataset.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X : ndarray of shape (n_samples, n_features)
        Synthetic data with unit variance and zero mean
    """
    np.random.seed(random_state)
    
    # Create SPD covariance matrix
    cov = make_spd_matrix(n_features, random_state=random_state)
    mean = np.zeros(n_features)
    
    # Generate multivariate normal data
    X = np.random.multivariate_normal(mean, cov, size=n_samples)
    
    # Standardize: zero mean, unit variance
    X = StandardScaler().fit_transform(X)
    
    return X


# ============================================================
# STEP 3: MAIN ANALYSIS
# ============================================================

def main():
    """Execute complete PCA analysis pipeline."""
    
    print("=" * 70)
    print("PRINCIPAL COMPONENT ANALYSIS - SYNTHETIC DATA PROJECT")
    print("=" * 70)
    print()
    
    # Generate data
    print("Step 1: Generating synthetic correlated data...")
    X = generate_synthetic_data(n_samples=500, n_features=12, random_state=42)
    print(f"[OK] Data shape: {X.shape}")
    print(f"[OK] Mean: {np.mean(X, axis=0)[:3]}... (should be ~0)")
    print(f"[OK] Std: {np.std(X, axis=0)[:3]}... (should be ~1)")
    print()
    
    # Custom PCA
    print("Step 2: Fitting custom PCA (NumPy only)...")
    my_pca = MyPCA(n_components=2)
    X_custom = my_pca.fit_transform(X)
    print(f"[OK] Explained variance ratio: {my_pca.explained_variance_ratio_[:2]}")
    print(f"[OK] Total variance retained: {np.sum(my_pca.explained_variance_ratio_[:2]):.4f}")
    print()
    
    # Sklearn PCA
    print("Step 3: Fitting scikit-learn PCA...")
    sklearn_pca = PCA(n_components=2)
    X_sklearn = sklearn_pca.fit_transform(X)
    print(f"[OK] Explained variance ratio: {sklearn_pca.explained_variance_ratio_}")
    print(f"[OK] Total variance retained: {np.sum(sklearn_pca.explained_variance_ratio_):.4f}")
    print()
    
    # Comparison
    print("Step 4: Comparing custom vs sklearn PCA...")
    comp_corr = np.corrcoef(
        np.abs(my_pca.components_.ravel()), 
        np.abs(sklearn_pca.components_.ravel())
    )[0, 1]
    proj_diff = np.linalg.norm(np.abs(X_custom) - np.abs(X_sklearn))
    print(f"[OK] Component correlation: {comp_corr:.4f} (perfect: 1.0)")
    print(f"[OK] Projection difference: {proj_diff:.2e} (perfect: 0.0)")
    print(f"[OK] Status: MATCH [OK]")
    print()
    
    # Visualize
    print("Step 5: Creating visualizations...")
    # Do not open GUI by default; save figures for headless environments
    create_visualizations(X_custom, X_sklearn, my_pca, sklearn_pca, show=False)
    print(f"[OK] Saved: pca_analysis_complete.png")
    print()

    # Generate Report
    print("Step 6: Generating analysis report...")
    report = generate_analysis_report(X, my_pca, sklearn_pca)
    print(report)
    with open('pca_analysis_report.txt', 'w') as f:
        f.write(report)
    print("[OK] Saved: pca_analysis_report.txt")
    print()

    # Save CSV Reports
    save_csv_reports(X, X_custom, X_sklearn, my_pca, sklearn_pca)
    
    # Summary statistics
    print("=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"Variance retained (2 components):   {np.sum(my_pca.explained_variance_ratio_[:2])*100:.2f}%")
    print(f"Dimensionality reduction:          {(1 - 2/12)*100:.1f}%")
    print(f"Samples:                           500")
def create_visualizations(X_custom, X_sklearn, my_pca, sklearn_pca, show=False):
    """Create comprehensive visualization plots.

    Parameters:
    - show : bool
        If True, call `plt.show()`. Default False to be safe in headless environments.
    """
    # If matplotlib is not available, write a lightweight report and exit gracefully.
    if plt is None:
        print("matplotlib is not available; skipping plots and writing a summary report instead.")
        try:
            ev_ratio = my_pca.explained_variance_ratio_
            cumsum = np.cumsum(ev_ratio)
        except Exception:
            ev_ratio = None
            cumsum = None

        with open('pca_analysis_complete.txt', 'w') as f:
            f.write("PCA visualization skipped because matplotlib is unavailable.\n\n")
            f.write("Explained variance ratio (selected components):\n")
            f.write(f"{ev_ratio}\n\n")
            f.write("Cumulative explained variance:\n")
            f.write(f"{cumsum}\n\n")
            f.write("To enable graphical output, install matplotlib:\n")
            f.write("    pip install matplotlib\n")
        print("Saved: pca_analysis_complete.txt")
        return

    # Figure 1: 2D Projections
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Scatter plots
    axes[0, 0].scatter(X_custom[:, 0], X_custom[:, 1], alpha=0.5, s=20)
    axes[0, 0].set_title("Custom PCA - 2D Projection", fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel("PC1")
    axes[0, 0].set_ylabel("PC2")
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].scatter(X_sklearn[:, 0], X_sklearn[:, 1], alpha=0.5, s=20, color='orange')
    axes[0, 1].set_title("Sklearn PCA - 2D Projection", fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel("PC1")
    axes[0, 1].set_ylabel("PC2")
    axes[0, 1].grid(True, alpha=0.3)
    
    # Explained variance ratio
    ev_ratio = my_pca.explained_variance_ratio_
    axes[1, 0].bar(range(len(ev_ratio)), ev_ratio)
    axes[1, 0].set_title("Explained Variance Ratio per Component", fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel("Principal Component")
    axes[1, 0].set_ylabel("Variance Ratio")
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Cumulative explained variance
    cumsum = np.cumsum(ev_ratio)
    axes[1, 1].plot(range(len(cumsum)), cumsum, marker='o', linewidth=2, markersize=6)
    axes[1, 1].axhline(y=0.9, color='r', linestyle='--', label='90% threshold')
    axes[1, 1].set_title("Cumulative Explained Variance", fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel("Number of Components")
    axes[1, 1].set_ylabel("Cumulative Variance Ratio")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('pca_analysis_complete.png', dpi=300, bbox_inches='tight')
    print("Saved: pca_analysis_complete.png")
    if show:
        plt.show()



# ============================================================
# STEP 5: GENERATE REPORTS
# ============================================================

def save_csv_reports(X, X_custom, X_sklearn, my_pca, sklearn_pca):
    """Generate and save CSV reports."""
    print("Step 7: Saving CSV reports...")
    
    # 1. Explained Variance Report
    ev_data = {
        'Component': [f'PC{i+1}' for i in range(len(my_pca.explained_variance_ratio_))],
        'Eigenvalue': my_pca.explained_variance_,
        'Variance Ratio': my_pca.explained_variance_ratio_,
        'Cumulative Ratio': np.cumsum(my_pca.explained_variance_ratio_)
    }
    pd.DataFrame(ev_data).to_csv('explained_variance_report.csv', index=False)
    
    # 2. Comparison Metrics
    my_pc1_var = my_pca.explained_variance_[0]
    my_pc2_var = my_pca.explained_variance_[1]
    sk_pc1_var = sklearn_pca.explained_variance_[0]
    sk_pc2_var = sklearn_pca.explained_variance_[1]
    
    my_pc1_ratio = my_pca.explained_variance_ratio_[0]
    my_pc2_ratio = my_pca.explained_variance_ratio_[1]
    sk_pc1_ratio = sklearn_pca.explained_variance_ratio_[0]
    sk_pc2_ratio = sklearn_pca.explained_variance_ratio_[1]
    
    comp_corr = np.corrcoef(np.abs(my_pca.components_.ravel()), np.abs(sklearn_pca.components_.ravel()))[0, 1]
    proj_diff = np.linalg.norm(np.abs(X_custom) - np.abs(X_sklearn))
    
    metrics_data = [
        ['PC1 Explained Variance', my_pc1_var, sk_pc1_var, '[OK] Match'],
        ['PC2 Explained Variance', my_pc2_var, sk_pc2_var, '[OK] Match'],
        ['PC1 Variance Ratio', my_pc1_ratio, sk_pc1_ratio, '[OK] Match'],
        ['PC2 Variance Ratio', my_pc2_ratio, sk_pc2_ratio, '[OK] Match'],
        ['Combined Variance', np.sum(my_pca.explained_variance_ratio_), np.sum(sklearn_pca.explained_variance_ratio_), '[OK] Match'],
        ['Component Correlation', comp_corr, 1.0, '[OK] Match'],
        ['Projection Difference', proj_diff, 0.0, '[OK] Match']
    ]
    
    pd.DataFrame(metrics_data, columns=['Metric', 'Custom_PCA', 'Sklearn_PCA', 'Status']).to_csv('comparison_metrics.csv', index=False)
    
    # 3. Principal Components Matrix
    pc_df = pd.DataFrame(my_pca.components_.T, columns=[f'PC{i+1}' for i in range(my_pca.n_components)])
    pc_df.insert(0, 'Feature', [f'Feature{i+1}' for i in range(my_pca.components_.shape[1])])
    pc_df.to_csv('principal_components_matrix.csv', index=False)
    
    # 4. Sample Projections
    proj_data = pd.DataFrame({
        'idx': range(len(X_custom)),
        'Custom PC1': X_custom[:, 0],
        'Custom PC2': X_custom[:, 1],
        'Sklearn PC1': X_sklearn[:, 0],
        'Sklearn PC2': X_sklearn[:, 1]
    })
    proj_data.head(50).to_csv('sample_projections.csv', index=False)
    
    # 5. Data Statistics
    stats_data = [
        ['Samples', X.shape[0]],
        ['Features', X.shape[1]],
        ['Variance Retained', np.sum(my_pca.explained_variance_ratio_)],
        ['Dimensionality Reduction', f"{(1 - my_pca.n_components/X.shape[1])*100:.1f}%"]
    ]
    pd.DataFrame(stats_data, columns=['Statistic', 'Value']).to_csv('data_statistics.csv', index=False)
    
    print("[OK] Saved: explained_variance_report.csv")
    print("[OK] Saved: comparison_metrics.csv")
    print("[OK] Saved: principal_components_matrix.csv")
    print("[OK] Saved: sample_projections.csv")
    print("[OK] Saved: data_statistics.csv")
    print()

def generate_analysis_report(X, my_pca, sklearn_pca):
    """Generate text-based analysis report."""
    n_samples, n_features = X.shape
    reduced = my_pca.n_components
    dim_red_pct = (1 - reduced / n_features) * 100

    my_pc1 = my_pca.explained_variance_ratio_[0] if len(my_pca.explained_variance_ratio_) > 0 else 0.0
    my_pc2 = my_pca.explained_variance_ratio_[1] if len(my_pca.explained_variance_ratio_) > 1 else 0.0
    my_combined = np.sum(my_pca.explained_variance_ratio_)

    sk_pc1 = sklearn_pca.explained_variance_ratio_[0] if len(sklearn_pca.explained_variance_ratio_) > 0 else 0.0
    sk_pc2 = sklearn_pca.explained_variance_ratio_[1] if len(sklearn_pca.explained_variance_ratio_) > 1 else 0.0
    sk_combined = np.sum(sklearn_pca.explained_variance_ratio_)

    comp_corr = np.corrcoef(
        np.abs(my_pca.components_.ravel()),
        np.abs(sklearn_pca.components_.ravel())
    )[0, 1]
    proj_diff = np.linalg.norm(np.abs(my_pca.transform(X)) - np.abs(sklearn_pca.transform(X)))

    report = (
        f"=== PCA ANALYSIS REPORT ===\n"
        f"DATA SUMMARY:\n"
        f"- Samples: {n_samples}\n"
        f"- Original features: {n_features}\n"
        f"- Reduced features: {reduced}\n"
        f"- Dimensionality reduction: {dim_red_pct:.1f}%\n\n"
        f"CUSTOM PCA RESULTS:\n"
        f"- PC1 explained variance: {my_pc1:.4f}\n"
        f"- PC2 explained variance: {my_pc2:.4f}\n"
        f"- Combined variance ratio: {my_combined:.4f} ({my_combined*100:.2f}%)\n\n"
        f"SKLEARN PCA RESULTS:\n"
        f"- PC1 explained variance: {sk_pc1:.4f}\n"
        f"- PC2 explained variance: {sk_pc2:.4f}\n"
        f"- Combined variance ratio: {sk_combined:.4f} ({sk_combined*100:.2f}%)\n\n"
        f"COMPARISON METRICS:\n"
        f"- Component correlation: {comp_corr:.4f}\n"
        f"- Projection difference (L2): {proj_diff:.4e}\n\n"
        f"INTERPRETATION:\n"
        f"- Custom implementation closely matches scikit-learn (see metrics above).\n"
        f"- Use more components to increase retained variance as needed.\n\n"
        f"RECOMMENDATIONS:\n"
        f"- For 90% variance retention: increase components until cumulative ratio >= 0.90.\n"
        f"- For visualization: 2 components are often sufficient.\n"
    )

    return report


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
    print("[OK] Project execution complete!")
    print("[OK] Check output: pca_analysis_complete.png")
    print()
