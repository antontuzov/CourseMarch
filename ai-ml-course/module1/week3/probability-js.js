// Probability & Statistics for AI/ML - JavaScript Examples
// Week 3: Probability & Statistics

class Probability {
  // Generate random number between 0 and 1
  static random() {
    return Math.random();
  }

  // Generate random integer between min and max (inclusive)
  static randomInt(min, max) {
    return Math.floor(Math.random() * (max - min + 1)) + min;
  }

  // Simulate a coin flip (0 = tails, 1 = heads)
  static coinFlip() {
    return Math.random() < 0.5 ? 0 : 1;
  }

  // Simulate rolling a die with n sides
  static rollDie(sides = 6) {
    return this.randomInt(1, sides);
  }

  // Calculate probability of an event based on simulations
  static simulateProbability(eventFunction, trials = 10000) {
    let successCount = 0;
    
    for (let i = 0; i < trials; i++) {
      if (eventFunction()) {
        successCount++;
      }
    }
    
    return successCount / trials;
  }

  // Calculate factorial
  static factorial(n) {
    if (n <= 1) return 1;
    return n * this.factorial(n - 1);
  }

  // Calculate combinations: C(n, k) = n! / (k! * (n-k)!)
  static combinations(n, k) {
    if (k > n || k < 0) return 0;
    return this.factorial(n) / (this.factorial(k) * this.factorial(n - k));
  }

  // Binomial probability: P(X = k) = C(n, k) * p^k * (1-p)^(n-k)
  static binomialProbability(n, k, p) {
    return this.combinations(n, k) * Math.pow(p, k) * Math.pow(1 - p, n - k);
  }

  // Simulate binomial distribution
  static simulateBinomial(n, p, trials = 10000) {
    const results = new Array(n + 1).fill(0);
    
    for (let i = 0; i < trials; i++) {
      let successes = 0;
      for (let j = 0; j < n; j++) {
        if (Math.random() < p) {
          successes++;
        }
      }
      results[successes]++;
    }
    
    // Convert to probabilities
    return results.map(count => count / trials);
  }
}

class ProbabilityDistributions {
  // Uniform distribution: all outcomes equally likely
  static uniform(min, max) {
    return min + Math.random() * (max - min);
  }

  // Bernoulli distribution: single trial with probability p
  static bernoulli(p) {
    return Math.random() < p ? 1 : 0;
  }

  // Binomial distribution: n trials with probability p
  static binomial(n, p) {
    let successes = 0;
    for (let i = 0; i < n; i++) {
      if (Math.random() < p) {
        successes++;
      }
    }
    return successes;
  }

  // Geometric distribution: number of trials until first success
  static geometric(p) {
    let trials = 1;
    while (Math.random() > p) {
      trials++;
    }
    return trials;
  }

  // Exponential distribution: time between events in Poisson process
  static exponential(lambda) {
    return -Math.log(1 - Math.random()) / lambda;
  }

  // Normal distribution using Box-Muller transform
  static normal(mean = 0, stdDev = 1) {
    let u = 0, v = 0;
    while (u === 0) u = Math.random(); // Converting [0,1) to (0,1)
    while (v === 0) v = Math.random();
    
    const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    return mean + stdDev * z;
  }
}

// Bayes' Theorem: P(A|B) = P(B|A) * P(A) / P(B)
class BayesTheorem {
  static calculate(prior, likelihood, evidence) {
    return (likelihood * prior) / evidence;
  }

  // Example: Medical test
  static medicalTestExample() {
    // Prior probability of disease
    const prior = 0.01; // 1% of population has disease
    
    // Likelihood: probability of positive test given disease
    const likelihood = 0.99; // 99% accurate when disease present
    
    // Evidence: probability of positive test
    const evidence = (0.99 * 0.01) + (0.02 * 0.99); // P(positive|disease)*P(disease) + P(positive|no disease)*P(no disease)
    
    // Posterior: probability of disease given positive test
    const posterior = BayesTheorem.calculate(prior, likelihood, evidence);
    
    console.log("Medical Test Bayes' Theorem Example:");
    console.log(`P(Disease) = ${prior}`);
    console.log(`P(Positive|Disease) = ${likelihood}`);
    console.log(`P(Positive) = ${evidence.toFixed(5)}`);
    console.log(`P(Disease|Positive) = ${posterior.toFixed(5)} (${(posterior * 100).toFixed(2)}%)`);
    
    return posterior;
  }
}

// Demonstration of probability concepts
function demonstrateProbability() {
  console.log("Probability & Statistics for AI/ML - JavaScript Examples");
  console.log("====================================================");

  // Coin flip simulation
  console.log("\n1. Coin Flip Simulation:");
  const coinFlips = 10000;
  let heads = 0;
  for (let i = 0; i < coinFlips; i++) {
    if (Probability.coinFlip() === 1) {
      heads++;
    }
  }
  console.log(`Flipped coin ${coinFlips} times`);
  console.log(`Heads: ${heads} (${(heads / coinFlips * 100).toFixed(2)}%)`);
  console.log(`Tails: ${coinFlips - heads} (${((coinFlips - heads) / coinFlips * 100).toFixed(2)}%)`);

  // Dice roll simulation
  console.log("\n2. Dice Roll Simulation:");
  const diceRolls = 6000;
  const diceCounts = new Array(7).fill(0); // Index 0 unused, 1-6 for dice faces
  for (let i = 0; i < diceRolls; i++) {
    const roll = Probability.rollDie();
    diceCounts[roll]++;
  }
  console.log(`Rolled die ${diceRolls} times:`);
  for (let i = 1; i <= 6; i++) {
    console.log(`  ${i}: ${diceCounts[i]} times (${(diceCounts[i] / diceRolls * 100).toFixed(2)}%)`);
  }

  // Binomial probability
  console.log("\n3. Binomial Probability:");
  const n = 10; // 10 trials
  const p = 0.5; // 50% probability of success
  console.log(`Binomial distribution: n=${n}, p=${p}`);
  for (let k = 0; k <= n; k++) {
    const prob = Probability.binomialProbability(n, k, p);
    console.log(`  P(X = ${k}) = ${prob.toFixed(5)}`);
  }

  // Simulate binomial distribution
  console.log("\n4. Simulated Binomial Distribution:");
  const simulatedProbs = Probability.simulateBinomial(n, p, 10000);
  console.log(`Simulated probabilities for n=${n}, p=${p}:`);
  for (let k = 0; k <= n; k++) {
    console.log(`  P(X = ${k}) ≈ ${simulatedProbs[k].toFixed(5)}`);
  }

  // Bayes' Theorem example
  console.log("\n5. Bayes' Theorem Example:");
  BayesTheorem.medicalTestExample();

  // Distribution sampling
  console.log("\n6. Distribution Sampling:");
  console.log("Normal distribution samples (mean=0, stdDev=1):");
  for (let i = 0; i < 5; i++) {
    console.log(`  Sample ${i + 1}: ${ProbabilityDistributions.normal().toFixed(5)}`);
  }

  console.log("\nExponential distribution samples (lambda=1):");
  for (let i = 0; i < 5; i++) {
    console.log(`  Sample ${i + 1}: ${ProbabilityDistributions.exponential(1).toFixed(5)}`);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateProbability();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Probability, ProbabilityDistributions, BayesTheorem };
}