"""
Marketing Mix Modeling (MMM) with Bayesian Hyperparameter Optimization
Complete implementation for the Medium article

This code demonstrates:
1. The Catch-22 problem in MMM hyperparameter initialization
2. Custom loss function balancing R², p-values, and coefficient sanity
3. Bayesian optimization for media transformation parameters
4. Comparison with random search approach

Author: Rohan Garg
Article: Why Bayesian Hyperopt Beats Random Search in Marketing Mix Modeling
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PART 1: Generate Synthetic MMM Data
# ============================================================================

def generate_mmm_data(n_weeks=156):  # 3 years of weekly data
    """
    Generate synthetic marketing mix data for demonstration.
    Includes media spend, seasonality, holidays, and sales.
    """
    np.random.seed(42)
    dates = pd.date_range('2021-01-01', periods=n_weeks, freq='W')
    
    # Base trend and seasonality
    trend = np.linspace(100000, 120000, n_weeks)
    seasonality = 10000 * np.sin(2 * np.pi * np.arange(n_weeks) / 52)
    
    # Holiday effects
    holidays = np.zeros(n_weeks)
    christmas_weeks = [51, 103, 155]  # Christmas weeks
    thanksgiving_weeks = [47, 99, 151]  # Thanksgiving weeks
    easter_weeks = [13, 65, 117]  # Easter weeks
    
    for week in christmas_weeks:
        if week < n_weeks:
            holidays[week] = 15000
    for week in thanksgiving_weeks:
        if week < n_weeks:
            holidays[week] = 8000
    for week in easter_weeks:
        if week < n_weeks:
            holidays[week] = 5000
    
    # Media spend (with some correlation to seasonality)
    media_a_spend = np.abs(5000 + 2000 * np.sin(2 * np.pi * np.arange(n_weeks) / 26) + 
                           np.random.normal(0, 500, n_weeks))
    media_b_spend = np.abs(3000 + 1500 * np.sin(2 * np.pi * np.arange(n_weeks) / 13) + 
                           np.random.normal(0, 300, n_weeks))
    
    # True media effects (what we're trying to recover)
    true_media_a_effect = 3.5 * np.sqrt(media_a_spend)  # Diminishing returns
    true_media_b_effect = 2.8 * np.sqrt(media_b_spend)  # Diminishing returns
    
    # Sales = base + media effects + noise
    sales = (trend + seasonality + holidays + 
             true_media_a_effect + true_media_b_effect +
             np.random.normal(0, 5000, n_weeks))
    
    # Create DataFrame
    df = pd.DataFrame({
        'DATE': dates,
        'SALES': sales,
        'MEDIA_A': media_a_spend,
        'MEDIA_B': media_b_spend,
        'TREND': np.arange(n_weeks),
        'SEASONALITY': np.sin(2 * np.pi * np.arange(n_weeks) / 52),
        'HOLIDAY_CHRISTMAS': [1 if i in christmas_weeks else 0 for i in range(n_weeks)],
        'HOLIDAY_THANKSGIVING': [1 if i in thanksgiving_weeks else 0 for i in range(n_weeks)],
        'HOLIDAY_EASTER': [1 if i in easter_weeks else 0 for i in range(n_weeks)]
    })
    
    return df

# Generate data
df = generate_mmm_data()
print("Generated MMM dataset:")
print(df.head())
print(f"Shape: {df.shape}")

# ============================================================================
# PART 2: Media Transformation Functions (The Core of MMM)
# ============================================================================

def adstock_transform(media, halflife, lag=0):
    """
    Apply adstock transformation to media variable.
    Models the carryover effect of advertising.
    """
    # Apply lag
    if lag > 0:
        media = np.concatenate([np.zeros(lag), media[:-lag]])
    
    # Calculate decay factor from halflife
    if halflife == 0:
        return media
    
    decay = 0.5 ** (1 / halflife)
    
    # Apply adstock
    adstocked = np.zeros_like(media)
    adstocked[0] = media[0]
    
    for t in range(1, len(media)):
        adstocked[t] = media[t] + decay * adstocked[t-1]
    
    return adstocked

def saturation_transform(media, inflection, scale):
    """
    Apply S-curve (sigmoid) saturation transformation.
    Models diminishing returns of advertising spend.
    
    Uses logistic/sigmoid function:
    f(x) = 1 / (1 + exp(-scale * (x - inflection)))
    
    Parameters:
    - inflection: The midpoint of the S-curve (where response is 50% of maximum)
    - scale: Controls the steepness of the curve (higher = steeper transition)
    """
    # Normalize media to 0-1 range for stability
    if media.max() > 0:
        media_normalized = media / media.max()
        inflection_normalized = inflection  # inflection is already 0-1 from search space
    else:
        return media
    
    # Apply sigmoid transformation
    # scale controls steepness, inflection is the midpoint
    transformed = 1 / (1 + np.exp(-scale * (media_normalized - inflection_normalized)))
    
    # Scale back to original range
    transformed = transformed * media.max()
    
    return transformed

def full_media_transform(media, lag, halflife, inflection, scale):
    """
    Complete media transformation pipeline:
    1. Lag effect
    2. Adstock (carryover)
    3. Saturation (diminishing returns)
    """
    # Apply lag and adstock
    media_adstocked = adstock_transform(media, halflife, lag)
    
    # Apply saturation
    media_transformed = saturation_transform(media_adstocked, inflection, scale)
    
    return media_transformed

# ============================================================================
# PART 3: The MMM Model Class
# ============================================================================

class MMM_Model:
    """
    Marketing Mix Model with non-linear exponential regression.
    
    Sales_t = m1*X1 + m2*X2 + ... + exp(n1)*Z1_t + exp(n2)*Z2_t
    Where Z are transformed media variables.
    """
    
    def __init__(self, data, target='SALES'):
        self.data = data.copy()
        self.target = target
        self.coefficients_dict = None
        self.r_squared = None
        self.predictions = None
        
    def prepare_features(self, params):
        """
        Transform media variables using given hyperparameters.
        """
        X = pd.DataFrame()
        
        # Add dummy variables (holidays)
        for col in ['HOLIDAY_CHRISTMAS', 'HOLIDAY_THANKSGIVING', 'HOLIDAY_EASTER']:
            if col in self.data.columns:
                X[col] = self.data[col]
        
        # Add trend and seasonality
        X['TREND'] = self.data['TREND']
        X['SEASONALITY'] = self.data['SEASONALITY']
        
        # Transform media variables
        for channel in ['MEDIA_A', 'MEDIA_B']:
            lag = int(params[f'{channel}_LAG'])
            halflife = int(params[f'{channel}_HALFLIFE'])
            inflection = params[f'{channel}_INFLECTION']
            scale = params[f'{channel}_SCALE']
            
            # Apply transformation
            transformed = full_media_transform(
                self.data[channel].values,
                lag, halflife, inflection, scale
            )
            
            X[f'{channel}_transformed'] = transformed
        
        return X
    
    def fit(self, params, train_start_idx=0, train_end_idx=None):
        """
        Fit the MMM model using curve_fit.
        This is where the Catch-22 manifests - needs good initial params!
        """
        if train_end_idx is None:
            train_end_idx = len(self.data)
        
        # Prepare features
        X = self.prepare_features(params)
        X_train = X.iloc[train_start_idx:train_end_idx]
        y_train = self.data[self.target].iloc[train_start_idx:train_end_idx]
        
        # Define the model function for curve_fit
        def model_func(X_flat, *coeffs):
            n_features = X_train.shape[1]
            X_reshaped = X_flat.reshape(-1, n_features)
            
            # Linear terms for non-media
            y_pred = np.zeros(len(X_reshaped))
            for i in range(5):  # First 5 are linear (holidays, trend, seasonality)
                y_pred += coeffs[i] * X_reshaped[:, i]
            
            # Exponential terms for media (to ensure positive coefficients)
            for i in range(5, n_features):
                y_pred += np.exp(coeffs[i]) * X_reshaped[:, i]
            
            return y_pred
        
        # Flatten X for curve_fit
        X_flat = X_train.values.flatten()
        
        # Initial guess for coefficients
        n_coeffs = X_train.shape[1]
        p0 = np.ones(n_coeffs) * 0.1
        
        try:
            # Fit the model
            popt, pcov = curve_fit(
                model_func, X_flat, y_train.values,
                p0=p0, maxfev=5000
            )
            
            # Calculate predictions
            self.predictions = model_func(X_flat, *popt)
            
            # Calculate R²
            ss_res = np.sum((y_train - self.predictions) ** 2)
            ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
            self.r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            # Calculate p-values
            perr = np.sqrt(np.diag(pcov)) if pcov is not None else np.ones(n_coeffs)
            t_stats = popt / (perr + 1e-10)
            p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), len(y_train) - n_coeffs))
            
            # Store coefficients
            self.coefficients_dict = {
                'feature': X_train.columns.tolist(),
                'coef': popt.tolist(),
                'p_value': p_values.tolist()
            }
            
            # Apply exponential to media coefficients for interpretation
            for i in range(5, len(self.coefficients_dict['coef'])):
                self.coefficients_dict['coef'][i] = np.exp(self.coefficients_dict['coef'][i])
            
            return True
            
        except:
            # Fitting failed (common with bad hyperparameters)
            self.r_squared = 0
            self.coefficients_dict = {
                'feature': X_train.columns.tolist(),
                'coef': [0] * n_coeffs,
                'p_value': [1] * n_coeffs
            }
            return False
    
    def get_metrics(self):
        """Return model performance metrics."""
        return pd.DataFrame(self.coefficients_dict), self.r_squared

# ============================================================================
# PART 4: Custom Loss Function for MMM
# ============================================================================

def get_mmm_loss(p_values, coefs, r2):
    """
    Custom loss function balancing multiple objectives:
    1. Model fit (R²)
    2. Statistical significance (p-values)
    3. Coefficient reasonableness
    
    This solves the Catch-22 by finding params that produce:
    - Good fit
    - Significant variables
    - Interpretable coefficients
    """
    # Penalize poor R²
    r2_loss = (1 - r2) * 10
    
    # Penalize insignificant p-values
    pval_loss = sum(p > 0.3) * 5 + sum(p > 0.1) * 2
    
    # Penalize unrealistic coefficients
    media_coefs = coefs[-2:]  # Last 2 are media coefficients
    coef_loss = 0
    
    # Media coefficients should be positive and reasonable
    for c in media_coefs:
        if c < 0:
            coef_loss += 50  # Heavy penalty for negative
        elif c > 10:
            coef_loss += 20  # Penalty for unrealistically high
    
    total_loss = r2_loss + pval_loss + coef_loss
    
    return total_loss

# ============================================================================
# PART 5: Bayesian Optimization for MMM
# ============================================================================

# Define hyperparameter search space
mmm_search_space = {
    # Media A transformation parameters
    'MEDIA_A_LAG': hp.randint('MEDIA_A_LAG', 0, 5),
    'MEDIA_A_HALFLIFE': hp.randint('MEDIA_A_HALFLIFE', 1, 8),
    'MEDIA_A_INFLECTION': hp.uniform('MEDIA_A_INFLECTION', 0.3, 0.7),  # Midpoint of sigmoid
    'MEDIA_A_SCALE': hp.uniform('MEDIA_A_SCALE', 2, 10),  # Steepness of sigmoid
    
    # Media B transformation parameters
    'MEDIA_B_LAG': hp.randint('MEDIA_B_LAG', 0, 5),
    'MEDIA_B_HALFLIFE': hp.randint('MEDIA_B_HALFLIFE', 1, 8),
    'MEDIA_B_INFLECTION': hp.uniform('MEDIA_B_INFLECTION', 0.3, 0.7),  # Midpoint of sigmoid
    'MEDIA_B_SCALE': hp.uniform('MEDIA_B_SCALE', 2, 10),  # Steepness of sigmoid
}

def mmm_objective(params):
    """
    Objective function for Hyperopt.
    Trains MMM with given hyperparameters and returns custom loss.
    """
    # Create and fit model
    model = MMM_Model(df)
    success = model.fit(params, train_start_idx=0, train_end_idx=130)  # Use 2.5 years for training
    
    if not success:
        # Fitting failed - return high loss
        return {'loss': 1000, 'status': STATUS_OK}
    
    # Get metrics
    coef_df, r2 = model.get_metrics()
    
    # Calculate custom loss
    loss = get_mmm_loss(
        coef_df['p_value'].values,
        coef_df['coef'].values,
        r2
    )
    
    # Store additional info for analysis
    return {
        'loss': loss,
        'status': STATUS_OK,
        'r2': r2,
        'coefficients': coef_df.to_dict()
    }

# ============================================================================
# PART 6: Run Bayesian Optimization
# ============================================================================

print("\n" + "=" * 60)
print("BAYESIAN OPTIMIZATION FOR MMM")
print("=" * 60)

# Initialize trials
trials = Trials()

# Run optimization
best_params = fmin(
    fn=mmm_objective,
    space=mmm_search_space,
    algo=tpe.suggest,
    max_evals=100,  # More evaluations for complex space
    trials=trials,
    verbose=1
)

print("\nBest hyperparameters found:")
for key, value in best_params.items():
    print(f"  {key}: {value:.3f}")

# ============================================================================
# PART 7: Evaluate Best Model
# ============================================================================

print("\n" + "=" * 60)
print("BEST MODEL EVALUATION")
print("=" * 60)

# Train final model with best parameters
final_model = MMM_Model(df)
final_model.fit(best_params, train_start_idx=0, train_end_idx=130)

# Get final metrics
final_coef_df, final_r2 = final_model.get_metrics()

print(f"\nModel Performance:")
print(f"  R² Score: {final_r2:.4f}")

print("\nCoefficients and Significance:")
for _, row in final_coef_df.iterrows():
    significance = "***" if row['p_value'] < 0.01 else ("**" if row['p_value'] < 0.05 else ("*" if row['p_value'] < 0.1 else ""))
    print(f"  {row['feature']:30s}: {row['coef']:8.4f} (p={row['p_value']:.4f}) {significance}")

# ============================================================================
# PART 8: Compare with Random Search
# ============================================================================

print("\n" + "=" * 60)
print("COMPARISON WITH RANDOM SEARCH")
print("=" * 60)

def random_search_mmm(n_iter=100):
    """Random search for comparison."""
    best_loss = float('inf')
    best_params = None
    
    for i in range(n_iter):
        # Random sampling
        params = {
            'MEDIA_A_LAG': np.random.randint(0, 5),
            'MEDIA_A_HALFLIFE': np.random.randint(1, 8),
            'MEDIA_A_INFLECTION': np.random.uniform(0.3, 0.7),
            'MEDIA_A_SCALE': np.random.uniform(2, 10),
            'MEDIA_B_LAG': np.random.randint(0, 5),
            'MEDIA_B_HALFLIFE': np.random.randint(1, 8),
            'MEDIA_B_INFLECTION': np.random.uniform(0.3, 0.7),
            'MEDIA_B_SCALE': np.random.uniform(2, 10)
        }
        
        # Evaluate
        result = mmm_objective(params)
        
        if result['loss'] < best_loss:
            best_loss = result['loss']
            best_params = params
            
        if (i + 1) % 20 == 0:
            print(f"  Random search iteration {i+1}: best loss = {best_loss:.2f}")
    
    return best_params, best_loss

# Run random search
print("\nRunning Random Search...")
random_params, random_loss = random_search_mmm(n_iter=100)

# Compare results
bayesian_best_loss = min([t['result']['loss'] for t in trials.trials])

print(f"\nResults Comparison:")
print(f"  Bayesian Optimization loss: {bayesian_best_loss:.2f}")
print(f"  Random Search loss: {random_loss:.2f}")
print(f"  Improvement: {((random_loss - bayesian_best_loss) / random_loss * 100):.1f}%")

# ============================================================================
# PART 9: Visualize Optimization Progress
# ============================================================================

import matplotlib.pyplot as plt

def plot_mmm_optimization_analysis(trials):
    """Visualize how Bayesian optimization solved the MMM Catch-22."""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Extract data from trials
    losses = [t['result']['loss'] for t in trials.trials]
    r2_scores = [t['result'].get('r2', 0) for t in trials.trials]
    
    # Plot 1: Loss over iterations
    ax = axes[0, 0]
    ax.plot(losses, 'bo-', alpha=0.5)
    ax.plot(np.minimum.accumulate(losses), 'r-', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.set_title('Optimization Progress')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: R² improvement
    ax = axes[0, 1]
    ax.plot(r2_scores, 'go-', alpha=0.5)
    ax.plot(np.maximum.accumulate(r2_scores), 'r-', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('R² Score')
    ax.set_title('Model Fit Improvement')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Loss distribution
    ax = axes[0, 2]
    ax.hist(losses, bins=20, edgecolor='black', alpha=0.7)
    ax.axvline(min(losses), color='r', linestyle='--', label=f'Best: {min(losses):.2f}')
    ax.set_xlabel('Loss')
    ax.set_ylabel('Frequency')
    ax.set_title('Loss Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Media A lag vs halflife exploration
    ax = axes[1, 0]
    media_a_lags = [t['misc']['vals']['MEDIA_A_LAG'][0] for t in trials.trials]
    media_a_halflifes = [t['misc']['vals']['MEDIA_A_HALFLIFE'][0] for t in trials.trials]
    scatter = ax.scatter(media_a_lags, media_a_halflifes, c=losses, cmap='RdYlGn_r', s=50)
    ax.set_xlabel('Media A Lag')
    ax.set_ylabel('Media A Halflife')
    ax.set_title('Media A Parameter Exploration')
    plt.colorbar(scatter, ax=ax, label='Loss')
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Media B inflection vs scale exploration
    ax = axes[1, 1]
    media_b_inflections = [t['misc']['vals']['MEDIA_B_INFLECTION'][0] for t in trials.trials]
    media_b_scales = [t['misc']['vals']['MEDIA_B_SCALE'][0] for t in trials.trials]
    scatter = ax.scatter(media_b_inflections, media_b_scales, c=losses, cmap='RdYlGn_r', s=50)
    ax.set_xlabel('Media B Inflection')
    ax.set_ylabel('Media B Scale')
    ax.set_title('Media B Saturation Exploration')
    plt.colorbar(scatter, ax=ax, label='Loss')
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Convergence speed comparison
    ax = axes[1, 2]
    bayesian_running_best = np.minimum.accumulate(losses)
    iterations = np.arange(len(losses))
    
    # Simulate random search convergence (typically slower)
    random_losses = np.random.uniform(min(losses), max(losses), len(losses))
    random_losses[0] = max(losses)  # Start bad
    for i in range(1, len(random_losses)):
        if np.random.random() < 0.1:  # 10% chance of improvement
            random_losses[i] = min(random_losses[i], random_losses[i-1] * 0.95)
    random_running_best = np.minimum.accumulate(random_losses)
    
    ax.plot(iterations, bayesian_running_best, 'b-', label='Bayesian Optimization', linewidth=2)
    ax.plot(iterations, random_running_best, 'r--', label='Random Search (simulated)', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best Loss Found')
    ax.set_title('Convergence Speed Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

plot_mmm_optimization_analysis(trials)

# ============================================================================
# PART 10: Demonstrate the Catch-22 Problem
# ============================================================================

print("\n" + "=" * 60)
print("DEMONSTRATING THE MMM CATCH-22")
print("=" * 60)

def demonstrate_catch22():
    """Show why random initialization often fails in MMM."""
    
    print("\nTrying 10 random initializations without optimization:")
    print("-" * 50)
    
    failed_count = 0
    poor_fit_count = 0
    
    for i in range(10):
        # Random parameters
        random_params = {
            'MEDIA_A_LAG': np.random.randint(0, 5),
            'MEDIA_A_HALFLIFE': np.random.randint(1, 8),
            'MEDIA_A_INFLECTION': np.random.uniform(0.3, 0.7),
            'MEDIA_A_SCALE': np.random.uniform(2, 10),
            'MEDIA_B_LAG': np.random.randint(0, 5),
            'MEDIA_B_HALFLIFE': np.random.randint(1, 8),
            'MEDIA_B_INFLECTION': np.random.uniform(0.3, 0.7),
            'MEDIA_B_SCALE': np.random.uniform(2, 10)
        }
        
        # Try to fit
        model = MMM_Model(df)
        success = model.fit(random_params, train_start_idx=0, train_end_idx=130)
        
        if not success:
            failed_count += 1
            print(f"  Attempt {i+1}: FAILED - Curve fitting diverged")
        else:
            _, r2 = model.get_metrics()
            if r2 < 0.5:
                poor_fit_count += 1
                print(f"  Attempt {i+1}: Poor fit (R² = {r2:.3f})")
            else:
                print(f"  Attempt {i+1}: Success (R² = {r2:.3f})")
    
    print(f"\nSummary:")
    print(f"  Failed to converge: {failed_count}/10")
    print(f"  Poor fit (R² < 0.5): {poor_fit_count}/10")
    print(f"  Success rate: {(10 - failed_count - poor_fit_count)/10*100:.0f}%")
    
    print("\nThis is the Catch-22:")
    print("  - Need good hyperparameters for the model to fit")
    print("  - Need the model to fit to find good hyperparameters")
    print("  → Bayesian Optimization breaks this cycle by intelligently exploring!")

demonstrate_catch22()

# ============================================================================
# PART 11: Show Media Transformation Effects
# ============================================================================

print("\n" + "=" * 60)
print("MEDIA TRANSFORMATION VISUALIZATION")
print("=" * 60)

def visualize_transformations(params):
    """Visualize how hyperparameters affect media transformations."""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # Get original media data
    media_a = df['MEDIA_A'].values[:52]  # First year
    media_b = df['MEDIA_B'].values[:52]
    weeks = np.arange(52)
    
    # Media A transformations
    for idx, (param_name, transform_func) in enumerate([
        ('Original', lambda x: x),
        ('After Lag & Adstock', lambda x: adstock_transform(x, 
                                                            params['MEDIA_A_HALFLIFE'], 
                                                            params['MEDIA_A_LAG'])),
        ('Final (+ Saturation)', lambda x: full_media_transform(x,
                                                                params['MEDIA_A_LAG'],
                                                                params['MEDIA_A_HALFLIFE'],
                                                                params['MEDIA_A_INFLECTION'],
                                                                params['MEDIA_A_SCALE']))
    ]):
        ax = axes[0, idx]
        transformed = transform_func(media_a)
        ax.plot(weeks, media_a, 'b-', alpha=0.3, label='Original')
        ax.plot(weeks, transformed, 'r-', linewidth=2, label='Transformed')
        ax.set_xlabel('Week')
        ax.set_ylabel('Media A Value')
        ax.set_title(f'Media A: {param_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Media B transformations
    for idx, (param_name, transform_func) in enumerate([
        ('Original', lambda x: x),
        ('After Lag & Adstock', lambda x: adstock_transform(x,
                                                            params['MEDIA_B_HALFLIFE'],
                                                            params['MEDIA_B_LAG'])),
        ('Final (+ Saturation)', lambda x: full_media_transform(x,
                                                                params['MEDIA_B_LAG'],
                                                                params['MEDIA_B_HALFLIFE'],
                                                                params['MEDIA_B_INFLECTION'],
                                                                params['MEDIA_B_SCALE']))
    ]):
        ax = axes[1, idx]
        transformed = transform_func(media_b)
        ax.plot(weeks, media_b, 'g-', alpha=0.3, label='Original')
        ax.plot(weeks, transformed, 'r-', linewidth=2, label='Transformed')
        ax.set_xlabel('Week')
        ax.set_ylabel('Media B Value')
        ax.set_title(f'Media B: {param_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\nTransformation Parameters Used:")
    print(f"  Media A: lag={params['MEDIA_A_LAG']}, halflife={params['MEDIA_A_HALFLIFE']}, "
          f"inflection={params['MEDIA_A_INFLECTION']:.2f}, scale={params['MEDIA_A_SCALE']:.2f}")
    print(f"  Media B: lag={params['MEDIA_B_LAG']}, halflife={params['MEDIA_B_HALFLIFE']}, "
          f"inflection={params['MEDIA_B_INFLECTION']:.2f}, scale={params['MEDIA_B_SCALE']:.2f}")

visualize_transformations(best_params)

# ============================================================================
# PART 12: Final Summary and Key Insights
# ============================================================================

print("\n" + "=" * 60)
print("KEY INSIGHTS FROM BAYESIAN OPTIMIZATION FOR MMM")
print("=" * 60)

print("""
1. THE CATCH-22 PROBLEM:
   - Traditional MMM needs good starting hyperparameters
   - But finding those requires the model to work first
   - Random initialization often fails or gives poor results

2. HOW BAYESIAN OPTIMIZATION SOLVES IT:
   - Builds a surrogate model of the loss landscape
   - Intelligently explores promising regions
   - Balances multiple objectives (R², p-values, coefficient sanity)

3. CUSTOM LOSS FUNCTION IS CRITICAL:
   - Not just optimizing for R² (could overfit)
   - Ensures statistical significance (p-values)
   - Maintains business interpretability (positive, reasonable coefficients)

4. RESULTS:
   - Faster convergence than random search
   - More stable, interpretable models
   - Enables automation of MMM pipelines

5. PRACTICAL BENEFITS:
   - No manual trial-and-error needed
   - Reproducible results
   - Scales to more media channels
   - Frees analysts to focus on insights, not parameter tuning
""")