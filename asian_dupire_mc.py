"""
Dupire Local Volatility Pricer for Asian Options
Monte Carlo simulation comparing Local Vol vs Black-Scholes
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

# ============================================================================
# PART 1: MODEL PARAMETERS
# ============================================================================

# Market parameters
S0 = 95.0          # Initial stock price
K = 100.0           # Strike price
T = 1.0             # Maturity (1 year)
r = 0.05            # Risk-free rate

# Simulation parameters
N_PATHS = 10000     # Number of Monte Carlo paths
N_STEPS = 365       # Time steps for discretization
dt = T / N_STEPS    # Time step size
sqrt_dt = np.sqrt(dt)

np.random.seed(42)  # For reproducibility


# ============================================================================
# PART 2: GENERATE IMPLIED VOLATILITY SMILE
# ============================================================================
# Real markets show "volatility smile" - different strikes trade at different IVs
# Equity markets typically show NEGATIVE SKEW (puts more expensive than calls)

def generate_implied_vol_surface():
    """
    Creates a realistic implied volatility surface with:
    - Strike range: 80 to 120
    - Maturity range: 0.5 to 1.5 years
    - Negative skew (typical in equity markets)
    - Convexity (smile shape)
    """

    K_range = np.linspace(80, 120, 9)      # 9 strikes
    T_range = np.linspace(0.5, 1.5, 5)     # 5 maturities

    # Create meshgrid for surface
    K_grid, T_grid = np.meshgrid(K_range, T_range)

    # Parameterized smile: σ(K,T) = σ_ATM + skew*m + convexity*m² + term_structure
    # where m = log(K/S0) is log-moneyness

    sigma_ATM = 0.20           # At-the-money vol (20%)
    skew = -0.15               # Negative skew coefficient
    convexity = 0.05           # Smile curvature
    term_structure = 0.02      # Vol increases with maturity

    moneyness = np.log(K_grid / S0)

    IV_surface = (sigma_ATM +
                  skew * moneyness +
                  convexity * moneyness**2 +
                  term_structure * np.sqrt(T_grid))

    # Floor at 5% to avoid negative vols
    IV_surface = np.maximum(IV_surface, 0.05)

    return K_range, T_range, IV_surface


# ============================================================================
# PART 3: COMPUTE DUPIRE LOCAL VOLATILITY
# ============================================================================
# Dupire's formula relates IMPLIED vol (market) to LOCAL vol (model):
#
# σ_local²(K,T) = [∂σ_IV²/∂T + ...] / [1 + d1√T * ∂σ_IV/∂K + ...]
#
# We use FINITE DIFFERENCES to estimate derivatives numerically

def compute_dupire_local_vol(K_range, T_range, IV_surface):
    """
    Compute local volatility using simplified Dupire formula.

    Key insight: If IV is flat, local vol = IV (Black-Scholes).
    If IV has skew, local vol adjusts to reproduce market prices.
    """

    # Create interpolator for smooth derivatives
    # RegularGridInterpolator expects (T, K) ordering for the grid
    iv_interp = RegularGridInterpolator((T_range, K_range), IV_surface,
                                         method='cubic', bounds_error=False,
                                         fill_value=None)

    # Initialize local vol grid (same dimensions as IV surface)
    local_vol_surface = np.zeros_like(IV_surface)

    dK = 1.0  # Finite difference step for strike
    dT = 0.05 # Finite difference step for time

    for i, T_val in enumerate(T_range):
        for j, K_val in enumerate(K_range):

            sigma_iv = IV_surface[i, j]

            # Compute ∂σ/∂K using centered finite difference
            if j == 0:  # Left boundary
                sigma_up = IV_surface[i, j+1]
                dSigma_dK = (sigma_up - sigma_iv) / (K_range[j+1] - K_val)
            elif j == len(K_range) - 1:  # Right boundary
                sigma_down = IV_surface[i, j-1]
                dSigma_dK = (sigma_iv - sigma_down) / (K_val - K_range[j-1])
            else:  # Interior points
                sigma_up = IV_surface[i, j+1]
                sigma_down = IV_surface[i, j-1]
                dSigma_dK = (sigma_up - sigma_down) / (K_range[j+1] - K_range[j-1])

            # Simplified Dupire approximation
            # Full formula is more complex - this captures the key adjustment
            adjustment_factor = 1.0 + K_val * np.sqrt(T_val) * dSigma_dK
            adjustment_factor = np.maximum(adjustment_factor, 0.3)  # Stability

            sigma_local = sigma_iv / np.sqrt(adjustment_factor)

            # Bound local vol between 5% and 60%
            local_vol_surface[i, j] = np.clip(sigma_local, 0.05, 0.60)

    return local_vol_surface


# ============================================================================
# PART 4: INTERPOLATE LOCAL VOL FOR SIMULATION
# ============================================================================
# During MC, we need σ_local(S_t, t) for ANY (S, t)
# Our grid only has discrete points, hence we need interpolation.

def get_local_vol(S, t, K_range, T_range, local_vol_surface):
    """
    Interpolate local volatility at arbitrary (S, t).
    Uses bilinear interpolation via RegularGridInterpolator.
    """

    # Clamp S and t to grid boundaries
    S_clamped = np.clip(S, K_range[0], K_range[-1])
    t_clamped = np.clip(t, T_range[0], T_range[-1])

    # Create interpolator
    lv_interp = RegularGridInterpolator((T_range, K_range), local_vol_surface,
                                         method='linear', bounds_error=False,
                                         fill_value=0.20)

    # Query at (t, S)
    return float(lv_interp((t_clamped, S_clamped)))


# ============================================================================
# PART 5: MONTE CARLO SIMULATION - LOCAL VOL
# ============================================================================
# Simulate stock paths using Euler-Maruyama:
# S_{t+dt} = S_t + r*S_t*dt + σ_local(S_t,t)*S_t*√dt*Z
# where Z ~ N(0,1)

def monte_carlo_asian_local_vol(K_range, T_range, local_vol_surface):
    """
    Price Asian call option using local volatility model.

    Asian option payoff = max(Average(S) - K, 0)
    where Average is arithmetic average over the path.
    """

    payoffs = np.zeros(N_PATHS)
    sample_paths = []  # Store first 20 paths for plotting

    for path_idx in range(N_PATHS):

        S = S0
        running_sum = 0.0
        path = [S0] if path_idx < 20 else None

        for step in range(N_STEPS):

            t = step * dt

            # Get local volatility at current (S, t)
            sigma_local = get_local_vol(S, t, K_range, T_range, local_vol_surface)

            # Generate standard normal random variable
            Z = np.random.standard_normal()

            # Euler-Maruyama step
            drift = r * S * dt
            diffusion = sigma_local * S * sqrt_dt * Z
            S = S + drift + diffusion

            # Prevent negative prices (shouldn't happen with reasonable params)
            S = max(S, 0.01)

            # Accumulate for arithmetic average
            running_sum += S

            if path is not None:
                path.append(S)

        # Compute Asian option payoff
        average_price = running_sum / N_STEPS
        payoff = max(average_price - K, 0.0)
        payoffs[path_idx] = payoff

        if path is not None:
            sample_paths.append(path)

    # Discount payoffs to present value
    option_price = np.exp(-r * T) * np.mean(payoffs)
    std_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(N_PATHS)

    return option_price, std_error, sample_paths


# ============================================================================
# PART 6: MONTE CARLO SIMULATION - BLACK-SCHOLES (COMPARISON)
# ============================================================================
# For comparison, price the same option under CONSTANT volatility (BS model)

def monte_carlo_asian_black_scholes(sigma_bs=0.20):
    """
    Price Asian call under Black-Scholes (constant vol).
    Uses geometric Brownian motion: dS = rS dt + σS dW
    """

    payoffs = np.zeros(N_PATHS)

    for path_idx in range(N_PATHS):

        S = S0
        running_sum = 0.0

        for step in range(N_STEPS):

            Z = np.random.standard_normal()

            # Exact solution for GBM over small interval
            # S_{t+dt} = S_t * exp((r - 0.5*σ²)*dt + σ*√dt*Z)
            S = S * np.exp((r - 0.5 * sigma_bs**2) * dt + sigma_bs * sqrt_dt * Z)
            running_sum += S

        average_price = running_sum / N_STEPS
        payoff = max(average_price - K, 0.0)
        payoffs[path_idx] = payoff

    option_price = np.exp(-r * T) * np.mean(payoffs)
    std_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(N_PATHS)

    return option_price, std_error


# ============================================================================
# PART 7: VISUALIZATION
# ============================================================================

def plot_results(K_range, T_range, IV_surface, local_vol_surface,
                 lv_price, lv_stderr, bs_price, bs_stderr, sample_paths):
    """
    Create comprehensive visualization of results.
    """

    fig = plt.figure(figsize=(15, 10))

    # ----- Plot 1: Implied Vol Surface (3D) -----
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    K_grid, T_grid = np.meshgrid(K_range, T_range)
    ax1.plot_surface(K_grid, T_grid, IV_surface * 100, cmap='viridis', alpha=0.8)
    ax1.set_xlabel('Strike')
    ax1.set_ylabel('Maturity')
    ax1.set_zlabel('Implied Vol (%)')
    ax1.set_title('Implied Volatility Surface')

    # ----- Plot 2: Local Vol Surface (3D) -----
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    ax2.plot_surface(K_grid, T_grid, local_vol_surface * 100, cmap='plasma', alpha=0.8)
    ax2.set_xlabel('Strike')
    ax2.set_ylabel('Maturity')
    ax2.set_zlabel('Local Vol (%)')
    ax2.set_title('Dupire Local Volatility Surface')

    # ----- Plot 3: Volatility Smile at T=1.0 -----
    ax3 = fig.add_subplot(2, 3, 3)
    T_idx = 2  # Index for T=1.0 (middle of 0.5 to 1.5)
    ax3.plot(K_range, IV_surface[T_idx, :] * 100, 'o-', label='Implied Vol', linewidth=2)
    ax3.plot(K_range, local_vol_surface[T_idx, :] * 100, 's-', label='Local Vol', linewidth=2)
    ax3.axvline(S0, color='gray', linestyle='--', alpha=0.5, label='ATM')
    ax3.set_xlabel('Strike')
    ax3.set_ylabel('Volatility (%)')
    ax3.set_title(f'Volatility Smile at T={T_range[T_idx]:.1f}')
    ax3.legend()
    ax3.grid(alpha=0.3)

    # ----- Plot 4: Sample MC Paths -----
    ax4 = fig.add_subplot(2, 3, 4)
    time_grid = np.linspace(0, T, N_STEPS + 1)
    for path in sample_paths:
        ax4.plot(time_grid, path, alpha=0.4, linewidth=0.8)
    ax4.axhline(K, color='red', linestyle='--', linewidth=2, label=f'Strike = {K}')
    ax4.set_xlabel('Time (years)')
    ax4.set_ylabel('Stock Price')
    ax4.set_title(f'Sample Paths (Local Vol, n={len(sample_paths)})')
    ax4.legend()
    ax4.grid(alpha=0.3)

    # ----- Plot 5: Price Comparison -----
    ax5 = fig.add_subplot(2, 3, 5)
    models = ['Local Vol', 'Black-Scholes']
    prices = [lv_price, bs_price]
    errors = [lv_stderr, bs_stderr]
    colors = ['#2563eb', '#64748b']

    bars = ax5.bar(models, prices, yerr=errors, capsize=10, color=colors, alpha=0.7)
    ax5.set_ylabel('Option Price ($)')
    ax5.set_title('Asian Call Option Price Comparison')
    ax5.grid(axis='y', alpha=0.3)

    # Add price labels on bars
    for bar, price, err in zip(bars, prices, errors):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height + err + 0.1,
                f'${price:.4f}\n±${err:.4f}',
                ha='center', va='bottom', fontsize=9)

    # ----- Plot 6: Summary Statistics -----
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')

    summary_text = f"""
    PRICING SUMMARY
    ═══════════════════════════════════
    
    Market Parameters:
      • Initial Spot (S₀): ${S0:.2f}
      • Strike (K): ${K:.2f}
      • Maturity (T): {T:.1f} year
      • Risk-free Rate (r): {r*100:.1f}%
    
    Simulation Parameters:
      • Monte Carlo Paths: {N_PATHS:,}
      • Time Steps: {N_STEPS}
      • dt: {dt:.4f}
    
    Results:
      • Local Vol Price: ${lv_price:.4f} ± ${lv_stderr:.4f}
      • Black-Scholes Price: ${bs_price:.4f} ± ${bs_stderr:.4f}
      • Difference: ${abs(lv_price - bs_price):.4f}
      • Relative Diff: {abs(lv_price - bs_price)/bs_price*100:.2f}%
    
    Key Insight:
    Local vol captures the smile's impact on 
    path distributions. The price difference 
    reflects model risk - using wrong vol 
    surface leads to mispricing.
    """

    ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    plt.savefig('dupire_asian_option_results.png', dpi=300, bbox_inches='tight')
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("DUPIRE LOCAL VOLATILITY PRICER - ASIAN OPTION")
    print("=" * 70)
    print()

    # Step 1: Generate implied vol surface
    print("[1/5] Generating implied volatility surface...")
    K_range, T_range, IV_surface = generate_implied_vol_surface()
    print(f"      Created {len(K_range)} x {len(T_range)} grid")
    print()

    # Step 2: Compute Dupire local vol
    print("[2/5] Computing Dupire local volatility...")
    local_vol_surface = compute_dupire_local_vol(K_range, T_range, IV_surface)
    print(f"      Local vol range: {local_vol_surface.min()*100:.2f}% to {local_vol_surface.max()*100:.2f}%")
    print()

    # Step 3: MC pricing with local vol
    print(f"[3/5] Running Monte Carlo with Local Vol ({N_PATHS:,} paths)...")
    lv_price, lv_stderr, sample_paths = monte_carlo_asian_local_vol(
        K_range, T_range, local_vol_surface
    )
    print(f"      Local Vol Price: ${lv_price:.4f} ± ${lv_stderr:.4f}")
    print()

    # Step 4: MC pricing with Black-Scholes
    print(f"[4/5] Running Monte Carlo with Black-Scholes ({N_PATHS:,} paths)...")
    bs_price, bs_stderr = monte_carlo_asian_black_scholes(sigma_bs=0.20)
    print(f"      Black-Scholes Price: ${bs_price:.4f} ± ${bs_stderr:.4f}")
    print()

    # Step 5: Visualize
    print("[5/5] Generating visualizations...")
    plot_results(K_range, T_range, IV_surface, local_vol_surface,
                 lv_price, lv_stderr, bs_price, bs_stderr, sample_paths)
    print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Price Difference: ${abs(lv_price - bs_price):.4f} ({abs(lv_price - bs_price)/bs_price*100:.2f}%)")
    print()
    print("Interpretation:")
    if lv_price < bs_price:
        print("  → Local vol price is LOWER than Black-Scholes")
        print("  → The volatility smile's negative skew reduces path variance")
        print("  → This is typical for equity options with put skew")
    else:
        print("  → Local vol price is HIGHER than Black-Scholes")
        print("  → Monte Carlo variance may be contributing to difference")
    print()
    print("Results saved to: dupire_asian_option_results.png")
    print("=" * 70)