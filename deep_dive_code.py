"""
Bayesian Hyperparameter Optimization Deep Dive
Complete working example demonstrating the concepts from the article

This code shows:
1. Basic Hyperopt setup
2. Comparison with Random Search
3. Visualization of the optimization process
4. How TPE algorithm guides the search

Author: Rohan Garg
Article: Bayesian Hyperparameter Optimization Made Simple
"""

import numpy as np
import pandas as pd
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import make_regression

# Generate synthetic dataset for demonstration
X, y = make_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)

# ============================================================================
# PART 1: Define the Objective Function
# ============================================================================

def objective(params):
    """
    Objective function to minimize.
    This represents the expensive model evaluation mentioned in the article.
    
    In real scenarios, this would be your model training + validation.
    """
    # Create model with given hyperparameters
    model = RandomForestRegressor(
        n_estimators=int(params['n_estimators']),
        max_depth=int(params['max_depth']),
        min_samples_split=int(params['min_samples_split']),
        min_samples_leaf=int(params['min_samples_leaf']),
        max_features=params['max_features'],
        random_state=42
    )
    
    # Evaluate using cross-validation (expensive operation)
    scores = cross_val_score(model, X, y, cv=3, scoring='neg_mean_squared_error')
    loss = -np.mean(scores)  # Minimize negative MSE
    
    # Return in format expected by Hyperopt
    return {'loss': loss, 'status': STATUS_OK}

# ============================================================================
# PART 2: Define the Search Space
# ============================================================================

# This corresponds to Θ (Theta) in the article's mathematical notation
search_space = {
    'n_estimators': hp.quniform('n_estimators', 50, 500, 50),
    'max_depth': hp.quniform('max_depth', 3, 15, 1),
    'min_samples_split': hp.quniform('min_samples_split', 2, 20, 1),
    'min_samples_leaf': hp.quniform('min_samples_leaf', 1, 10, 1),
    'max_features': hp.choice('max_features', ['sqrt', 'log2', 0.5, 0.8])
}

# ============================================================================
# PART 3: Bayesian Optimization with TPE
# ============================================================================

print("=" * 60)
print("BAYESIAN OPTIMIZATION WITH TPE")
print("=" * 60)

# Initialize Trials object to track the optimization history
trials = Trials()

# Run Bayesian optimization
best = fmin(
    fn=objective,           # f(θ) in the article
    space=search_space,     # Θ in the article  
    algo=tpe.suggest,       # TPE algorithm (Tree-structured Parzen Estimator)
    max_evals=50,           # Budget of evaluations
    trials=trials,          # Store history for analysis
    verbose=1
)

print("\nBest hyperparameters found:")
print(best)

# ============================================================================
# PART 4: Demonstrating TPE's Intelligence (as shown in article's example)
# ============================================================================

def analyze_tpe_behavior(trials, n_top=10):
    """
    Analyze how TPE separates good vs bad hyperparameters.
    This demonstrates the l(x) and g(x) distributions mentioned in the article.
    """
    # Extract results
    results = pd.DataFrame([
        {'trial': i, 
         'loss': trial['result']['loss'],
         **trial['misc']['vals']} 
        for i, trial in enumerate(trials.trials)
    ])
    
    # Sort by loss
    results_sorted = results.sort_values('loss')
    
    # Separate into good (top 25%) and bad (bottom 75%)
    # This is the γ (gamma) threshold in TPE
    threshold_idx = int(len(results) * 0.25)
    good_trials = results_sorted.head(threshold_idx)
    bad_trials = results_sorted.tail(len(results) - threshold_idx)
    
    print("\n" + "=" * 60)
    print("TPE DISTRIBUTION ANALYSIS")
    print("=" * 60)
    print(f"Good trials (l(x) distribution): {len(good_trials)} trials")
    print(f"Average loss: {good_trials['loss'].mean():.4f}")
    print(f"\nBad trials (g(x) distribution): {len(bad_trials)} trials")
    print(f"Average loss: {bad_trials['loss'].mean():.4f}")
    
    return good_trials, bad_trials

good_trials, bad_trials = analyze_tpe_behavior(trials)

# ============================================================================
# PART 5: Visualizing the Optimization Process
# ============================================================================

def plot_optimization_history(trials):
    """
    Visualize how the loss improves over iterations.
    Shows how Bayesian opt converges faster than random search would.
    """
    losses = [trial['result']['loss'] for trial in trials.trials]
    
    # Calculate running minimum (best found so far)
    running_min = np.minimum.accumulate(losses)
    
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Loss per iteration
    plt.subplot(1, 2, 1)
    plt.plot(losses, 'bo-', alpha=0.5, label='Loss per trial')
    plt.plot(running_min, 'r-', linewidth=2, label='Best found')
    plt.xlabel('Iteration')
    plt.ylabel('Loss (MSE)')
    plt.title('Optimization Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Distribution of explored values
    plt.subplot(1, 2, 2)
    n_estimators_values = [trial['misc']['vals']['n_estimators'][0] 
                           for trial in trials.trials]
    iteration_nums = list(range(len(n_estimators_values)))
    
    # Color points by their loss (good = green, bad = red)
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(losses)))
    sorted_indices = np.argsort(losses)
    color_map = np.zeros(len(losses), dtype=object)
    for i, idx in enumerate(sorted_indices):
        color_map[idx] = colors[i]
    
    plt.scatter(iteration_nums, n_estimators_values, c=color_map, s=50)
    plt.xlabel('Iteration')
    plt.ylabel('n_estimators sampled')
    plt.title('TPE Exploration Pattern\n(color: green=good, red=bad)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

plot_optimization_history(trials)

# ============================================================================
# PART 6: Comparison with Random Search (for article illustration)
# ============================================================================

def random_search(objective, search_space, max_evals=50):
    """
    Random search for comparison.
    This shows why Bayesian optimization is superior.
    """
    best_loss = float('inf')
    best_params = None
    history = []
    
    for i in range(max_evals):
        # Random sampling from search space
        params = {
            'n_estimators': np.random.randint(50, 501),
            'max_depth': np.random.randint(3, 16),
            'min_samples_split': np.random.randint(2, 21),
            'min_samples_leaf': np.random.randint(1, 11),
            'max_features': np.random.choice(['sqrt', 'log2', 0.5, 0.8])
        }
        
        # Evaluate
        result = objective(params)
        loss = result['loss']
        history.append(loss)
        
        # Track best
        if loss < best_loss:
            best_loss = loss
            best_params = params
    
    return best_params, best_loss, history

print("\n" + "=" * 60)
print("COMPARISON: RANDOM SEARCH")
print("=" * 60)

# Run random search
random_best, random_loss, random_history = random_search(objective, search_space)

# Compare results
bayesian_best_loss = min([trial['result']['loss'] for trial in trials.trials])

print(f"\nBayesian Optimization best loss: {bayesian_best_loss:.4f}")
print(f"Random Search best loss: {random_loss:.4f}")
print(f"Improvement: {((random_loss - bayesian_best_loss) / random_loss * 100):.1f}%")

# ============================================================================
# PART 7: Demonstrating Acquisition Function Behavior
# ============================================================================

def demonstrate_acquisition_function():
    """
    This demonstrates the Expected Improvement (EI) calculation
    as shown in Step 6 of the article.
    """
    print("\n" + "=" * 60)
    print("ACQUISITION FUNCTION EXAMPLE (from article Step 6)")
    print("=" * 60)
    
    # Recreate the example from the article
    # Current observations
    observations = pd.DataFrame({
        'x': [0.5, 1.2, 0.9],
        'RMSE': [120, 105, 100]
    })
    
    f_best = 100  # Current best
    
    # Candidate points with surrogate predictions
    candidates = pd.DataFrame({
        'x': [1.0, 1.3, 0.8],
        'μ(x)': [98, 105, 100],  # Predicted mean
        'σ(x)': [5, 10, 1]       # Predicted uncertainty
    })
    
    # Calculate Z-scores
    candidates['Z'] = (f_best - candidates['μ(x)']) / candidates['σ(x)']
    
    # Calculate Φ(Z) and φ(Z) using normal distribution
    from scipy.stats import norm
    candidates['Φ(Z)'] = norm.cdf(candidates['Z'])
    candidates['φ(Z)'] = norm.pdf(candidates['Z'])
    
    # Calculate Expected Improvement
    candidates['EI'] = ((f_best - candidates['μ(x)']) * candidates['Φ(Z)'] + 
                       candidates['σ(x)'] * candidates['φ(Z)'])
    
    print("\nCurrent observations:")
    print(observations.to_string(index=False))
    print(f"\nCurrent best (f_best): {f_best}")
    
    print("\nCandidate points evaluation:")
    print(candidates.to_string(index=False))
    
    best_candidate = candidates.loc[candidates['EI'].idxmax()]
    print(f"\nNext point to evaluate: x = {best_candidate['x']:.1f} (highest EI = {best_candidate['EI']:.3f})")
    print("\nThis balances:")
    print(f"  - Exploitation: x=1.0 has best predicted mean (98)")
    print(f"  - Exploration: x=1.3 has high uncertainty (σ=10)")

demonstrate_acquisition_function()

# ============================================================================
# Summary Statistics
# ============================================================================

print("\n" + "=" * 60)
print("OPTIMIZATION SUMMARY")
print("=" * 60)

# Calculate convergence speed
bayesian_running_min = np.minimum.accumulate([trial['result']['loss'] 
                                              for trial in trials.trials])
random_running_min = np.minimum.accumulate(random_history)

# Find iteration where 95% of final improvement was achieved
bayesian_95_iter = np.argmax(bayesian_running_min <= bayesian_best_loss * 1.05)
random_95_iter = np.argmax(random_running_min <= random_loss * 1.05)

print(f"\nIterations to reach 95% of best performance:")
print(f"  Bayesian Optimization: {bayesian_95_iter} iterations")
print(f"  Random Search: {random_95_iter} iterations")
print(f"  Speedup: {random_95_iter / bayesian_95_iter:.1f}x faster")

print("\nKey Insights:")
print("1. Bayesian optimization converges faster to good solutions")
print("2. TPE learns to avoid bad regions of the search space")
print("3. The acquisition function balances exploration vs exploitation")
print("4. Fewer evaluations needed = less computational cost")
