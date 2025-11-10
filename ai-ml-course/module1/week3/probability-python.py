"""
Probability & Statistics for AI/ML - Python Examples
Week 3: Probability & Statistics
"""

import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt


class ProbabilityDistributions:
    """Probability distributions examples"""
    
    @staticmethod
    def binomial_distribution():
        """Binomial distribution examples"""
        print("Binomial Distribution Examples:")
        print("-" * 30)
        
        # Parameters
        n = 10  # number of trials
        p = 0.5  # probability of success
        
        # Create binomial distribution
        binom_dist = stats.binom(n, p)
        
        # Calculate probabilities
        k_values = range(n + 1)
        probabilities = [binom_dist.pmf(k) for k in k_values]  # type: ignore
        
        print(f"Binomial distribution: n={n}, p={p}")
        for k, prob in zip(k_values, probabilities):
            print(f"  P(X = {k}) = {prob:.5f}")
        
        # Statistics
        mean, var, skew, kurt = binom_dist.stats(moments='mvsk')
        print(f"\nStatistics:")
        print(f"  Mean: {mean}")
        print(f"  Variance: {var}")
        print(f"  Std Dev: {np.sqrt(var):.5f}")
        
        # Plot
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.bar(k_values, probabilities)
        plt.xlabel('Number of Successes (k)')
        plt.ylabel('Probability')
        plt.title(f'Binomial Distribution (n={n}, p={p})')
        plt.grid(True, alpha=0.3)
        
        return binom_dist
    
    @staticmethod
    def normal_distribution():
        """Normal distribution examples"""
        print("\nNormal Distribution Examples:")
        print("-" * 30)
        
        # Parameters
        mu = 0    # mean
        sigma = 1 # standard deviation
        
        # Create normal distribution
        norm_dist = stats.norm(mu, sigma)
        
        # Calculate probabilities
        x_values = np.linspace(-4, 4, 100)
        pdf_values = norm_dist.pdf(x_values)  # type: ignore
        cdf_values = norm_dist.cdf(x_values)  # type: ignore
        
        print(f"Normal distribution: μ={mu}, σ={sigma}")
        print(f"P(X ≤ 0) = {norm_dist.cdf(0):.5f}")
        print(f"P(X ≤ 1) = {norm_dist.cdf(1):.5f}")
        print(f"P(-1 ≤ X ≤ 1) = {norm_dist.cdf(1) - norm_dist.cdf(-1):.5f}")
        
        # Statistics
        mean, var, skew, kurt = norm_dist.stats(moments='mvsk')
        print(f"\nStatistics:")
        print(f"  Mean: {mean}")
        print(f"  Variance: {var}")
        print(f"  Std Dev: {np.sqrt(var):.5f}")
        
        # Plot
        plt.subplot(1, 2, 2)
        plt.plot(x_values, pdf_values, 'b-', label='PDF')
        plt.plot(x_values, cdf_values, 'r-', label='CDF')
        plt.xlabel('x')
        plt.ylabel('Probability')
        plt.title(f'Normal Distribution (μ={mu}, σ={sigma})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        return norm_dist
    
    @staticmethod
    def poisson_distribution():
        """Poisson distribution examples"""
        print("\n\nPoisson Distribution Examples:")
        print("-" * 30)
        
        # Parameter
        lambda_param = 3  # average rate
        
        # Create Poisson distribution
        poisson_dist = stats.poisson(lambda_param)
        
        # Calculate probabilities
        k_values = range(10)
        probabilities = [poisson_dist.pmf(k) for k in k_values]  # type: ignore
        
        print(f"Poisson distribution: λ={lambda_param}")
        for k, prob in zip(k_values, probabilities):
            print(f"  P(X = {k}) = {prob:.5f}")
        
        # Statistics
        mean, var, skew, kurt = poisson_dist.stats(moments='mvsk')
        print(f"\nStatistics:")
        print(f"  Mean: {mean}")
        print(f"  Variance: {var}")
        print(f"  Std Dev: {np.sqrt(var):.5f}")
        
        return poisson_dist


class BayesTheorem:
    """Bayes' Theorem examples"""
    
    @staticmethod
    def medical_test_example():
        """Medical test example using Bayes' Theorem"""
        print("\n\nBayes' Theorem - Medical Test Example:")
        print("-" * 40)
        
        # Given information
        prior_disease = 0.01      # P(Disease)
        sensitivity = 0.99        # P(Positive|Disease)
        false_positive = 0.02     # P(Positive|No Disease)
        
        # Calculate P(Positive)
        prob_positive = (sensitivity * prior_disease) + (false_positive * (1 - prior_disease))
        
        # Calculate P(Disease|Positive) using Bayes' Theorem
        posterior_disease = (sensitivity * prior_disease) / prob_positive
        
        print("Medical Test Scenario:")
        print(f"P(Disease) = {prior_disease}")
        print(f"P(Positive|Disease) = {sensitivity}")
        print(f"P(Positive|No Disease) = {false_positive}")
        print(f"P(Positive) = {prob_positive:.5f}")
        print(f"P(Disease|Positive) = {posterior_disease:.5f} ({posterior_disease*100:.2f}%)")
        
        return posterior_disease


def simulate_probability_events():
    """Simulate probability events"""
    print("\n\nProbability Simulation Examples:")
    print("-" * 30)
    
    # Coin flip simulation
    np.random.seed(42)  # For reproducibility
    coin_flips = 10000
    coin_results = np.random.choice([0, 1], size=coin_flips)  # 0 = tails, 1 = heads
    heads_prob = np.sum(coin_results) / coin_flips
    
    print(f"Coin Flip Simulation ({coin_flips} flips):")
    print(f"  Heads: {np.sum(coin_results)} ({heads_prob*100:.2f}%)")
    print(f"  Tails: {coin_flips - np.sum(coin_results)} ({(1-heads_prob)*100:.2f}%)")
    
    # Dice roll simulation
    dice_rolls = 6000
    dice_results = np.random.choice(range(1, 7), size=dice_rolls)
    dice_counts = np.bincount(dice_results)[1:]  # Skip index 0
    
    print(f"\nDice Roll Simulation ({dice_rolls} rolls):")
    for i, count in enumerate(dice_counts, 1):
        print(f"  {i}: {count} times ({count/dice_rolls*100:.2f}%)")


def demonstrate_distributions():
    """Demonstrate probability distributions"""
    plt.figure(figsize=(15, 5))
    
    # Binomial distribution
    binom_dist = ProbabilityDistributions.binomial_distribution()
    
    # Normal distribution
    norm_dist = ProbabilityDistributions.normal_distribution()
    
    plt.tight_layout()
    plt.show()
    
    # Poisson distribution
    poisson_dist = ProbabilityDistributions.poisson_distribution()
    
    # Bayes' Theorem
    BayesTheorem.medical_test_example()
    
    # Probability simulations
    simulate_probability_events()


if __name__ == "__main__":
    demonstrate_distributions()