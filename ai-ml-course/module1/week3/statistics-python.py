"""
Statistical Analysis for AI/ML - Python Examples
Week 3: Probability & Statistics
"""

import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp, ttest_ind, chi2_contingency


class StatisticalAnalysis:
    """Statistical analysis examples"""
    
    @staticmethod
    def descriptive_statistics():
        """Descriptive statistics examples"""
        print("Descriptive Statistics Examples:")
        print("-" * 35)
        
        # Generate sample data
        np.random.seed(42)
        data1 = np.random.normal(5, 2, 100)  # mean=5, std=2, n=100
        data2 = np.random.normal(7, 2.5, 100)  # mean=7, std=2.5, n=100
        
        print("Dataset 1 (mean=5, std=2):")
        print(f"  Mean: {np.mean(data1):.5f}")
        print(f"  Median: {np.median(data1):.5f}")
        print(f"  Standard Deviation: {np.std(data1, ddof=1):.5f}")
        print(f"  Variance: {np.var(data1, ddof=1):.5f}")
        print(f"  Min: {np.min(data1):.5f}")
        print(f"  Max: {np.max(data1):.5f}")
        
        print("\nDataset 2 (mean=7, std=2.5):")
        print(f"  Mean: {np.mean(data2):.5f}")
        print(f"  Median: {np.median(data2):.5f}")
        print(f"  Standard Deviation: {np.std(data2, ddof=1):.5f}")
        print(f"  Variance: {np.var(data2, ddof=1):.5f}")
        
        # Correlation
        correlation = np.corrcoef(data1, data2)[0, 1]
        print(f"\nCorrelation between datasets: {correlation:.5f}")
        
        return data1, data2
    
    @staticmethod
    def hypothesis_testing():
        """Hypothesis testing examples"""
        print("\n\nHypothesis Testing Examples:")
        print("-" * 30)
        
        # Generate sample data
        np.random.seed(42)
        sample_data = np.random.normal(5, 2, 100)  # mean=5, std=2, n=100
        
        # One-sample t-test
        print("1. One-Sample T-Test:")
        hypothesized_mean = 5
        t_stat, p_value = ttest_1samp(sample_data, hypothesized_mean)  # type: ignore
        
        print(f"Sample mean: {np.mean(sample_data):.5f}")
        print(f"Hypothesized mean: {hypothesized_mean}")
        print(f"T-statistic: {t_stat:.5f}")
        print(f"P-value: {p_value:.5f}")
        print(f"Reject null hypothesis (α=0.05): {p_value < 0.05}")  # type: ignore
        
        # Two-sample t-test
        print("\n2. Two-Sample T-Test:")
        sample1 = np.random.normal(5, 2, 100)
        sample2 = np.random.normal(7, 2, 100)
        
        t_stat2, p_value2 = ttest_ind(sample1, sample2)  # type: ignore
        
        print(f"Sample 1 mean: {np.mean(sample1):.5f}")
        print(f"Sample 2 mean: {np.mean(sample2):.5f}")
        print(f"T-statistic: {t_stat2:.5f}")
        print(f"P-value: {p_value2:.5f}")
        print(f"Reject null hypothesis (α=0.05): {p_value2 < 0.05}")  # type: ignore
        
        return sample_data, sample1, sample2
    
    @staticmethod
    def chi_square_test():
        """Chi-square test examples"""
        print("\n\nChi-Square Test Examples:")
        print("-" * 25)
        
        # Chi-square test for independence
        # Contingency table example: Gender vs Preference
        #          Pref A  Pref B  Pref C  Total
        # Male       20      30      50     100
        # Female     30      40      30     100
        # Total      50      70      80     200
        
        observed = np.array([[20, 30, 50],
                            [30, 40, 30]])
        
        chi2, p, dof, expected = chi2_contingency(observed)  # type: ignore
        
        print("Contingency Table (Observed):")
        print("        Pref A  Pref B  Pref C")
        print(f"Male     {observed[0,0]}      {observed[0,1]}      {observed[0,2]}")
        print(f"Female   {observed[1,0]}      {observed[1,1]}      {observed[1,2]}")
        
        print(f"\nChi-square statistic: {chi2:.5f}")
        print(f"Degrees of freedom: {dof}")
        print(f"P-value: {p:.5f}")
        print(f"Reject null hypothesis (α=0.05): {p < 0.05}")  # type: ignore
        
        print("\nExpected frequencies:")
        print("        Pref A  Pref B  Pref C")
        print(f"Male     {expected[0,0]:.1f}   {expected[0,1]:.1f}   {expected[0,2]:.1f}")  # type: ignore
        print(f"Female   {expected[1,0]:.1f}   {expected[1,1]:.1f}   {expected[1,2]:.1f}")  # type: ignore
        
        return chi2, p, dof, expected


class MaximumLikelihoodEstimation:
    """Maximum Likelihood Estimation examples"""
    
    @staticmethod
    def mle_normal_distribution():
        """MLE for normal distribution parameters"""
        print("\n\nMaximum Likelihood Estimation - Normal Distribution:")
        print("-" * 55)
        
        # Generate sample data from normal distribution
        np.random.seed(42)
        true_mean, true_std = 5, 2
        sample_data = np.random.normal(true_mean, true_std, 1000)
        
        # MLE estimates (for normal distribution, these are the sample mean and std)
        mle_mean = np.mean(sample_data)
        mle_std = np.std(sample_data, ddof=1)  # ddof=1 for sample std deviation
        
        print(f"True parameters: mean={true_mean}, std={true_std}")
        print(f"MLE estimates: mean={mle_mean:.5f}, std={mle_std:.5f}")
        print(f"Estimation error for mean: {abs(true_mean - mle_mean):.5f}")
        print(f"Estimation error for std: {abs(true_std - mle_std):.5f}")
        
        return mle_mean, mle_std


def visualize_data(data1, data2):
    """Visualize statistical data"""
    plt.figure(figsize=(15, 5))
    
    # Histogram of datasets
    plt.subplot(1, 3, 1)
    plt.hist(data1, bins=20, alpha=0.7, label='Dataset 1', color='blue')
    plt.hist(data2, bins=20, alpha=0.7, label='Dataset 2', color='red')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.title('Histogram of Datasets')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Box plot
    plt.subplot(1, 3, 2)
    plt.boxplot([data1, data2], labels=['Dataset 1', 'Dataset 2'])  # type: ignore
    plt.ylabel('Value')
    plt.title('Box Plot Comparison')
    plt.grid(True, alpha=0.3)
    
    # Q-Q plot for normality
    plt.subplot(1, 3, 3)
    stats.probplot(data1, dist="norm", plot=plt)
    plt.title('Q-Q Plot (Dataset 1)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def demonstrate_statistics():
    """Demonstrate statistical analysis"""
    # Descriptive statistics
    data1, data2 = StatisticalAnalysis.descriptive_statistics()
    
    # Hypothesis testing
    sample_data, sample1, sample2 = StatisticalAnalysis.hypothesis_testing()
    
    # Chi-square test
    StatisticalAnalysis.chi_square_test()
    
    # Maximum Likelihood Estimation
    MaximumLikelihoodEstimation.mle_normal_distribution()
    
    # Visualize data
    visualize_data(data1, data2)


if __name__ == "__main__":
    demonstrate_statistics()