import torch
import numpy as np
import pandas as pd
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis, probplot

from diffusion import (
    DiffusionModel, 
    VolatilityDataset, 
    m_grid, 
    tau_grid,
    quantify_arbitrage_violations,
    calculate_shape_statistics,
    plot_3d_volatility_surface
)

# --- Constants ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH_TO_EVALUATE = "models/seed_42/best_model.pth" # <--- 指定要评估的模型路径
RESULTS_DIR = "master_evaluation_results"
# --- 新增：为不同类型的评估创建子目录 ---
ARBITRAGE_DIR = os.path.join(RESULTS_DIR, "1_Arbitrage_Constraint")
STYLED_FACTS_DIR = os.path.join(RESULTS_DIR, "2_Statistical_Stylized_Facts")
STATIC_SHAPE_PCA_DIR = os.path.join(RESULTS_DIR, "3_Static_Shape_PCA")
SURFACE_ANALYSIS_DIR = os.path.join(RESULTS_DIR, "4_Surface_Analysis")
PATHWISE_SIM_DIR = os.path.join(RESULTS_DIR, "5_Pathwise_Simulation")
# --- 新增目录 ---
QUANTILE_CALIBRATION_DIR = os.path.join(RESULTS_DIR, "7_Quantile_Calibration")

DATA_CSV_PATH = "final_spx_options_data.csv" 
SPLIT_DATE = "2020-01-01"
HQ_SAMPLING_NUM_STEPS = 2000
HQ_SAMPLING_ETA = 0.0
EVAL_BATCH_SIZE = 32
# --- 新增：路径模拟的参数 ---
PATH_SIM_SCENARIOS = 100 # 每个时间点的模拟次数
PATH_SIM_SAMPLING_STEPS = 50 # 模拟时使用的采样步数，可以少一些以提高速度
PATH_SIM_SAMPLING_ETA = 0.3 # 模拟时使用的随机性

ATM_IDX = np.where(np.isclose(m_grid, 1.0))[0][0]
TAU_1M_IDX = (np.abs(tau_grid - 1/12)).argmin()
# --- 新增：为分位数校准定义更多索引 ---
OTM_IDX = np.where(np.isclose(m_grid, 0.9))[0][0]
ITM_IDX = np.where(np.isclose(m_grid, 1.1))[0][0]
TAU_3M_IDX = (np.abs(tau_grid - 3/12)).argmin()
TAU_1W_IDX = (np.abs(tau_grid - 1/52)).argmin()
TAU_1D_IDX = (np.abs(tau_grid - 1/252)).argmin()

# --- Helper Functions ---
def load_model(model_path, device):
    """Loads a pre-trained DiffusionModel."""
    print(f"Loading model from {model_path}...")
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None
    model = DiffusionModel(device=device)
    try:
        checkpoint = torch.load(model_path, map_location=device)
        if 'generator' in checkpoint:
            model.load_state_dict(checkpoint['generator'])
        else:
            model.load_state_dict(checkpoint)
    except Exception as e:
        print(f"Error loading model state_dict: {e}")
        return None
    model.to(device)
    model.eval()
    print("Model loaded successfully.")
    return model

def plot_3d_surface(m_grid, tau_grid, surface_data, title, save_path):
    """Helper function to plot a 3D volatility surface."""
    M_grid, T_grid = np.meshgrid(m_grid, tau_grid, indexing='ij')
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(T_grid, M_grid, surface_data, cmap='viridis')
    ax.set_title(title)
    ax.set_xlabel('Tau (Maturity)')
    ax.set_ylabel('Moneyness')
    ax.set_zlabel('Value')
    ax.view_init(elev=30, azim=-60)
    plt.savefig(save_path)
    plt.close()

def plot_qq(data1, data2, label1, label2, title, save_path):
    """Creates a Q-Q plot to compare the distributions of two datasets."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Use scipy's probplot to get theoretical quantiles vs sample quantiles
    # This is more robust than np.percentile for comparing two samples
    osm, osr = probplot(data1, fit=False)
    osm2, osr2 = probplot(data2, fit=False)

    ax.scatter(osm, osm2, c='blue', alpha=0.7)
    
    # Add a 45-degree reference line
    min_val = min(np.min(osm), np.min(osm2))
    max_val = max(np.max(osm), np.max(osm2))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='y=x (Perfect Match)')
    
    ax.set_xlabel(f'Quantiles of {label1}')
    ax.set_ylabel(f'Quantiles of {label2}')
    ax.set_title(title)
    ax.grid(True)
    ax.legend()
    
    plt.savefig(save_path)
    plt.close(fig)

def generate_samples_batch(model, dataloader, device, num_steps, eta):
    """Generates a comprehensive set of samples for evaluation."""
    all_real_R, all_real_delta_g, all_real_g_t = [], [], []
    all_gen_R, all_gen_delta_g = [], []

    with torch.no_grad():
        for condition_batch, x_0_real_batch, _ in tqdm(dataloader, desc="Generating Evaluation Samples"):
            condition_batch = condition_batch.to(device)
            x_0_real_batch = x_0_real_batch.to(device)
            
            generated_output_batch = model.sample(condition_batch, device, num_steps=num_steps, eta=eta)
            
            # --- 修正：确保从正确的数据源提取 R 值 ---
            # 真实 R 值来自 dataloader 提供的 x_0_real_batch
            all_real_R.append(x_0_real_batch[:, ATM_IDX, TAU_1M_IDX, 0].cpu())
            # 生成的 R 值来自模型输出
            all_gen_R.append(generated_output_batch[:, ATM_IDX, TAU_1M_IDX, 0].cpu())
            
            # Extract delta_g surfaces
            all_real_delta_g.append(x_0_real_batch[:, :, :, 1].cpu())
            all_gen_delta_g.append(generated_output_batch[:, :, :, 1].cpu())
            
            # Extract g_t for context
            all_real_g_t.append(condition_batch[:, :, :, 0].cpu())

    real_data_out = {
        'R': torch.cat(all_real_R).numpy(),
        'delta_g': torch.cat(all_real_delta_g).numpy(),
        'g_t': torch.cat(all_real_g_t).numpy()
    }
    generated_data_out = {
        'R': torch.cat(all_gen_R).numpy(),
        'delta_g': torch.cat(all_gen_delta_g).numpy(),
        'g_t': torch.cat(all_real_g_t).numpy()
    }
    return real_data_out, generated_data_out

def visualize_static_features(generated_surfaces, real_surfaces, results_dir):
    """Creates and saves plots comparing the static features of generated and real surfaces."""
    print("--- Visualizing Static Features ---")
    
    mean_gen_surface = np.mean(generated_surfaces, axis=0)
    mean_real_surface = np.mean(real_surfaces, axis=0)
    
    plot_3d_volatility_surface(m_grid, tau_grid, mean_real_surface, title="Mean Real Volatility Surface", save_path=os.path.join(results_dir, "mean_real_surface_3d.png"))
    plot_3d_volatility_surface(m_grid, tau_grid, mean_gen_surface, title="Mean Generated Volatility Surface", save_path=os.path.join(results_dir, "mean_generated_surface_3d.png"))

    slice_maturities, slice_moneyness = [1/12, 3/12, 1], [0.9, 1.0, 1.1]
    maturity_indices = [(np.abs(tau_grid - m)).argmin() for m in slice_maturities]
    moneyness_indices = [(np.abs(m_grid - m)).argmin() for m in slice_moneyness]

    # Plot Volatility Smiles
    fig, axes = plt.subplots(1, len(slice_maturities), figsize=(18, 5), sharey=True)
    fig.suptitle('Volatility Smile Comparison', fontsize=16)
    for i, mat_idx in enumerate(maturity_indices):
        ax = axes[i]; maturity = slice_maturities[i]
        ax.plot(m_grid, real_surfaces[:, :, mat_idx].T, color='gray', alpha=0.1)
        ax.plot(m_grid, generated_surfaces[:, :, mat_idx].T, color='lightblue', alpha=0.1)
        ax.plot(m_grid, mean_real_surface[:, mat_idx], color='red', lw=2, label='Mean Real')
        ax.plot(m_grid, mean_gen_surface[:, mat_idx], color='blue', lw=2, label='Mean Generated')
        ax.set_title(f'T = {maturity*252:.0f} days'); ax.set_xlabel('Moneyness'); ax.legend(); ax.grid(True, linestyle='--', alpha=0.5)
        if i == 0: ax.set_ylabel('Volatility')
    plt.tight_layout(rect=[0, 0, 1, 0.96]); plt.savefig(os.path.join(results_dir, "volatility_smiles_comparison.png")); plt.close(fig)

    # Plot Term Structures
    fig, axes = plt.subplots(1, len(slice_moneyness), figsize=(18, 5), sharey=True)
    fig.suptitle('Term Structure Comparison', fontsize=16)
    for i, money_idx in enumerate(moneyness_indices):
        ax = axes[i]; moneyness = slice_moneyness[i]
        ax.plot(tau_grid, real_surfaces[:, money_idx, :].T, color='gray', alpha=0.1)
        ax.plot(tau_grid, generated_surfaces[:, money_idx, :].T, color='lightblue', alpha=0.1)
        ax.plot(tau_grid, mean_real_surface[money_idx, :], color='red', lw=2, label='Mean Real')
        ax.plot(tau_grid, mean_gen_surface[money_idx, :], color='blue', lw=2, label='Mean Generated')
        ax.set_title(f'Moneyness = {moneyness:.2f}'); ax.set_xlabel('Time to Maturity (Years)'); ax.legend(); ax.grid(True, linestyle='--', alpha=0.5)
        if i == 0: ax.set_ylabel('Volatility')
    plt.tight_layout(rect=[0, 0, 1, 0.96]); plt.savefig(os.path.join(results_dir, "term_structures_comparison.png")); plt.close(fig)
    
    print("Static feature visualizations saved.")

def evaluate_arbitrage(generated_sigma, real_sigma, results_dir):
    """
    Performs static no-arbitrage constraint assessment.
    """
    print("\n--- Running Static No-Arbitrage Constraint Assessment ---")
    os.makedirs(results_dir, exist_ok=True)
    
    m_tensor = torch.tensor(m_grid, dtype=torch.float32, device=DEVICE)[:, None]
    tau_tensor = torch.tensor(tau_grid, dtype=torch.float32, device=DEVICE)[None, :]
    
    # Batch quantify arbitrage violations
    arb_gen = pd.DataFrame(quantify_arbitrage_violations(torch.from_numpy(generated_sigma).to(DEVICE), m_tensor, tau_tensor, DEVICE))
    arb_real = pd.DataFrame(quantify_arbitrage_violations(torch.from_numpy(real_sigma).to(DEVICE), m_tensor, tau_tensor, DEVICE))

    # --- 更新报告以匹配 diffusion.py 的格式 ---
    # Create a combined summary dataframe
    summary_list = []
    for key in arb_gen.keys():
        if 'count' in key: continue # Skip raw counts
        summary_list.append({
            'Metric': key.replace('_', ' ').title(),
            'Generated': arb_gen[key].mean(),
            'Real': arb_real[key].mean()
        })
    summary = pd.DataFrame(summary_list).set_index('Metric')

    print("Arbitrage Violation Summary (Mean Rates and Magnitudes):")
    print(summary)
    summary.to_csv(os.path.join(results_dir, "arbitrage_violation_summary.csv"))

    # Time Series Plot
    arb_gen['total_penalty'] = arb_gen['calendar_violation_rate'] + arb_gen['vertical_violation_rate'] + arb_gen['butterfly_violation_rate']
    arb_real['total_penalty'] = arb_real['calendar_violation_rate'] + arb_real['vertical_violation_rate'] + arb_real['butterfly_violation_rate']
    
    # --- Total Arbitrage Penalty Time Series (Split into Raw and MA plots) ---
    
    # Plot for Raw Penalty Scores
    plt.figure(figsize=(15, 7))
    # Real: Red, solid, slightly thicker. Generated: Blue, dashed, thinner.
    plt.plot(arb_real.index, arb_real['total_penalty'], label='Real Data Penalty', color='red', linestyle='-', lw=1.5, alpha=0.8)
    plt.plot(arb_gen.index, arb_gen['total_penalty'], label='Generated Data Penalty', color='blue', linestyle='--', lw=1, alpha=0.7)
    plt.title('Time Series of Total Arbitrage Penalty Score (Raw Data)')
    plt.xlabel('Test Day Index')
    plt.ylabel('Total Penalty Score (Sum of Violation Rates)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, "arbitrage_penalty_timeseries_raw.png"))
    plt.close()

    # Plot for Moving Averages
    plt.figure(figsize=(15, 7))
    # Real: Red, solid. Generated: Blue, dashed. Both thicker for clarity.
    plt.plot(arb_real['total_penalty'].rolling(window=20).mean(), label='Real (20-day MA)', color='red', linestyle='-', lw=2)
    plt.plot(arb_gen['total_penalty'].rolling(window=20).mean(), label='Generated (20-day MA)', color='blue', linestyle='--', lw=2)
    plt.title('Time Series of Total Arbitrage Penalty Score (20-day MA)')
    plt.xlabel('Test Day Index')
    plt.ylabel('Total Penalty Score (Sum of Violation Rates)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, "arbitrage_penalty_timeseries_ma.png"))
    plt.close()

    # --- Decomposed Arbitrage Penalty Time Series (as separate square plots) ---
    plot_keys = ['calendar_violation_rate', 'vertical_violation_rate', 'butterfly_violation_rate']
    plot_titles = ['Calendar Spread', 'Vertical Spread', 'Butterfly Spread']
    file_suffixes = ['calendar', 'vertical', 'butterfly']

    for key, title, suffix in zip(plot_keys, plot_titles, file_suffixes):
        plt.figure(figsize=(12, 6))  # Create a rectangular figure
        # Real: Red, solid, thin. Generated: Blue, dashed, thin.
        plt.plot(arb_real.index, arb_real[key], label='Real', color='red', linestyle='-', lw=1, alpha=0.7)
        plt.plot(arb_gen.index, arb_gen[key], label='Generated', color='blue', linestyle='--', lw=1, alpha=0.7)
        plt.title(f'Decomposed Arbitrage Penalty: {title}')
        plt.xlabel('Test Day Index')
        plt.ylabel('Violation Rate')
        plt.legend()
        plt.grid(True, linestyle='--')
        plt.tight_layout()
        save_path = os.path.join(results_dir, f"arbitrage_penalty_decomposed_{suffix}.png")
        plt.savefig(save_path)
        plt.close()
    
    print(f"Arbitrage evaluation finished. Results saved to '{results_dir}'")

def visualize_pca_results(pca_real, pca_gen, real_flat, gen_flat, results_dir, pca_type):
    """
    Helper function to create all PCA-related visualizations.
    pca_type is a string like 'Static_Sigma' or 'Dynamic_DeltaG' for filenames.
    """
    # 1. Explained Variance and Similarity Tables
    explained_variance = pd.DataFrame({
        'PC': [f'PC-{i+1}' for i in range(10)],
        'Real Data': pca_real.explained_variance_ratio_, 'Generated Data': pca_gen.explained_variance_ratio_
    })
    pc_similarity = [np.dot(pca_real.components_[i], pca_gen.components_[i]) for i in range(3)]
    
    print(f"\n--- PCA Results ({pca_type}) ---")
    print("Explained Variance Ratio:\n", explained_variance.head())
    print("\nPC Similarity (Dot Product):\n", pd.Series(pc_similarity, index=['PC1', 'PC2', 'PC3']))
    explained_variance.to_csv(os.path.join(results_dir, f"pca_explained_variance_{pca_type}.csv"), index=False)
    pd.Series(pc_similarity, index=['PC1', 'PC2', 'PC3']).to_csv(os.path.join(results_dir, f"pca_similarity_{pca_type}.csv"))

    # 2. 3D Plots for PCs
    for i in range(3):
        plot_3d_surface(m_grid, tau_grid, pca_real.components_[i].reshape(len(m_grid), len(tau_grid)),
                        f'Real Data - {pca_type} PC{i+1}', os.path.join(results_dir, f"pca_real_{pca_type}_pc{i+1}_3d.png"))
        plot_3d_surface(m_grid, tau_grid, pca_gen.components_[i].reshape(len(m_grid), len(tau_grid)),
                        f'Generated Data - {pca_type} PC{i+1}', os.path.join(results_dir, f"pca_generated_{pca_type}_pc{i+1}_3d.png"))

    # 3. Scree Plot
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, 11), pca_real.explained_variance_ratio_, alpha=0.7, label='Real Data')
    plt.bar(range(1, 11), pca_gen.explained_variance_ratio_, alpha=0.7, label='Generated Data')
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title(f'Scree Plot for PCA ({pca_type})')
    plt.xticks(range(1, 11))
    plt.legend(); plt.grid(axis='y', linestyle='--')
    plt.savefig(os.path.join(results_dir, f"pca_scree_plot_{pca_type}.png")); plt.close()

    # 4. PC Projection Scatter Plot
    real_proj = pca_real.transform(real_flat)
    gen_proj = pca_gen.transform(gen_flat)
    plt.figure(figsize=(8, 8))
    plt.scatter(real_proj[:, 0], real_proj[:, 1], alpha=0.5, label='Real Data')
    plt.scatter(gen_proj[:, 0], gen_proj[:, 1], alpha=0.5, label='Generated Data')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title(f'Data Projection onto First Two PCs ({pca_type})')
    plt.legend(); plt.grid(True, linestyle='--')
    plt.axhline(0, color='black', linewidth=0.5); plt.axvline(0, color='black', linewidth=0.5)
    plt.savefig(os.path.join(results_dir, f"pca_projection_scatter_{pca_type}.png")); plt.close()

def evaluate_statistical_stylized_facts(generated_samples, real_samples, results_dir):
    """
    Performs dynamic statistical properties assessment (PCA, Distributions, Correlations).
    """
    print("\n--- Running Statistical Stylized Facts Assessment ---")
    os.makedirs(results_dir, exist_ok=True)

    # 1. PCA Analysis on delta_g
    real_delta_g_flat = real_samples['delta_g'].reshape(real_samples['delta_g'].shape[0], -1)
    gen_delta_g_flat = generated_samples['delta_g'].reshape(generated_samples['delta_g'].shape[0], -1)
    pca_real = PCA(n_components=10).fit(real_delta_g_flat)
    pca_gen = PCA(n_components=10).fit(gen_delta_g_flat)

    visualize_pca_results(pca_real, pca_gen, real_delta_g_flat, gen_delta_g_flat, results_dir, "Dynamic_DeltaG")

    # 2. Distribution and Correlation Analysis
    real_R, gen_R = real_samples['R'], generated_samples['R']
    real_atm_delta_g = np.mean(real_samples['delta_g'][:, ATM_IDX, :], axis=1)
    gen_atm_delta_g = np.mean(generated_samples['delta_g'][:, ATM_IDX, :], axis=1)

    # Distribution Plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6)); fig.suptitle('Distribution of Key Variables')
    sns.histplot(real_R, ax=axes[0], color='blue', label='Real', kde=True, stat="density", bins=50)
    sns.histplot(gen_R, ax=axes[0], color='red', label='Generated', kde=True, stat="density", bins=50)
    axes[0].set_title('Log-Returns (R)'); axes[0].legend()
    sns.histplot(real_atm_delta_g, ax=axes[1], color='blue', label='Real', kde=True, stat="density", bins=50)
    sns.histplot(gen_atm_delta_g, ax=axes[1], color='red', label='Generated', kde=True, stat="density", bins=50)
    axes[1].set_title('ATM Δg (Volatility Change)'); axes[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(results_dir, "key_variable_distributions.png")); plt.close()
    
    # --- 新增: Q-Q Plots ---
    plot_qq(real_R, gen_R, "Real", "Generated", "Q-Q Plot for Log-Returns (R)",
            os.path.join(results_dir, "qq_plot_R.png"))
    plot_qq(real_atm_delta_g, gen_atm_delta_g, "Real", "Generated", "Q-Q Plot for ATM Δg",
            os.path.join(results_dir, "qq_plot_atm_delta_g.png"))
    
    # Summary Statistics and Correlation Table
    stats_df = pd.DataFrame({
        'Metric': ['Mean', 'Std Dev', 'Skewness', 'Kurtosis', 'Correlation (R, Δg_atm)'],
        'Real Data': [np.mean(real_R), np.std(real_R), skew(real_R), kurtosis(real_R), np.corrcoef(real_R, real_atm_delta_g)[0, 1]],
        'Generated Data': [np.mean(gen_R), np.std(gen_R), skew(gen_R), kurtosis(gen_R), np.corrcoef(gen_R, gen_atm_delta_g)[0, 1]]
    })
    print("\nSummary Statistics and Leverage Effect:\n", stats_df)
    stats_df.to_csv(os.path.join(results_dir, "summary_statistics.csv"), index=False)
    
    print(f"Statistical stylized facts evaluation finished. Results saved to '{results_dir}'")

def evaluate_static_shape_pca(generated_sigma, real_sigma, results_dir):
    """
    Performs PCA on the absolute volatility surfaces (sigma) to evaluate static shape properties.
    """
    print("\n--- Running Static Shape PCA (on Absolute Surfaces) ---")
    os.makedirs(results_dir, exist_ok=True)

    # Reshape data for PCA
    real_sigma_flat = real_sigma.reshape(real_sigma.shape[0], -1)
    gen_sigma_flat = generated_sigma.reshape(generated_sigma.shape[0], -1)

    # Fit PCA models
    pca_real = PCA(n_components=10).fit(real_sigma_flat)
    pca_gen = PCA(n_components=10).fit(gen_sigma_flat)

    visualize_pca_results(pca_real, pca_gen, real_sigma_flat, gen_sigma_flat, results_dir, "Static_Sigma")

    print(f"Static shape PCA evaluation finished. Results saved to '{results_dir}'")

def visualize_surface_analysis(generated_sigma, real_sigma, results_dir):
    """Visualizes the mean surfaces and the error between them."""
    print("\n--- Running Surface Analysis (Mean Error) ---")
    os.makedirs(results_dir, exist_ok=True)
    
    mean_gen_surface = np.mean(generated_sigma, axis=0)
    mean_real_surface = np.mean(real_sigma, axis=0)
    error_surface = mean_gen_surface - mean_real_surface
    
    plot_3d_surface(m_grid, tau_grid, error_surface, 
                    "Mean Error Surface (Generated - Real)", 
                    os.path.join(results_dir, "mean_error_surface_3d.png"))
                    
    print(f"Surface analysis finished. Results saved to '{results_dir}'")

def evaluate_risk_and_stress_tests(model, test_dataset, device, results_dir):
    """
    执行假设性风险管理场景和历史危机验证。
    """
    print("\n--- Running Risk Management and Stress Test Scenarios ---")
    os.makedirs(results_dir, exist_ok=True)

    # --- 辅助函数 (内联定义或从外部导入) ---
    def black_scholes_price(sigma, m, tau, r, option_type='call'):
        epsilon = 1e-8
        sigma = torch.clamp(sigma, min=epsilon)
        tau = torch.clamp(tau, min=epsilon)
        m = torch.clamp(m, min=epsilon)
        d1 = (-torch.log(m) + (r + 0.5 * sigma**2) * tau) / (sigma * torch.sqrt(tau))
        d2 = d1 - sigma * torch.sqrt(tau)
        cdf_d1 = 0.5 * (1 + torch.erf(d1 / np.sqrt(2.0)))
        cdf_d2 = 0.5 * (1 + torch.erf(d2 / np.sqrt(2.0)))
        call_price = cdf_d1 - m * torch.exp(-r * tau) * cdf_d2
        if option_type == 'call': return call_price
        else: return call_price - 1 + m * torch.exp(-r * tau)

    def price_portfolio(sigma_surface, portfolio, r_surface, m_grid, tau_grid, device):
        total_value = torch.tensor(0.0, device=device)
        for position in portfolio:
            # 显式转换类型以增加稳健性
            m_idx = torch.abs(torch.tensor(m_grid, dtype=torch.float32) - position['strike_m']).argmin()
            tau_idx = torch.abs(torch.tensor(tau_grid, dtype=torch.float32) - position['tau']).argmin()
            sigma = sigma_surface[m_idx, tau_idx]
            r = r_surface[0, 0]
            price = black_scholes_price(sigma, torch.tensor(position['strike_m'], device=device), torch.tensor(position['tau'], device=device), r, option_type=position['type'])
            total_value += price * position['quantity']
        return total_value

    def get_item_by_date(dataset, target_date_str):
        target_date = pd.to_datetime(target_date_str)
        dates_series = pd.Series(dataset.dates)
        date_indices = dates_series[dates_series == target_date].index
        if len(date_indices) == 0:
            raise ValueError(f"Date {target_date_str} not found.")
        date_idx = date_indices[0]
        item_idx = date_idx - 2
        if item_idx < 0:
            raise ValueError(f"Date {target_date_str} is too early.")
        return dataset[item_idx]

    # --- 1. 假设性压力测试 (Hypothetical Stress Test) ---
    print("\n--- 1. Performing Hypothetical VaR/ES and Stress Test ---")
    portfolio = [
        {'type': 'call', 'strike_m': 1.05, 'tau': 1/12, 'quantity': 100},
        {'type': 'put',  'strike_m': 0.95, 'tau': 2/52, 'quantity': -150},
    ]
    start_condition, _, _ = test_dataset[0]
    start_condition = start_condition.to(device)
    g_t_surface = start_condition[:, :, 0]
    r_surface = start_condition[:, :, 5]
    current_sigma_surface = torch.exp(g_t_surface)
    current_portfolio_value = price_portfolio(current_sigma_surface, portfolio, r_surface, m_grid, tau_grid, device)

    # VaR/ES (这部分逻辑不变)
    num_scenarios = 1000
    start_condition_batch = start_condition.unsqueeze(0).repeat(num_scenarios, 1, 1, 1)
    generated_x_0_var = model.sample(start_condition_batch, device, num_steps=50, eta=0.3)
    g_t_batch_var = start_condition_batch[:, :, :, 0]
    delta_g_hat_batch_var = generated_x_0_var[:, :, :, 1]
    g_t_plus_1_batch_var = g_t_batch_var + delta_g_hat_batch_var
    future_sigma_surfaces = torch.exp(torch.clamp(g_t_plus_1_batch_var, -5.0, 5.0))
    future_values = [price_portfolio(s, portfolio, r_surface, m_grid, tau_grid, device).item() for s in future_sigma_surfaces]
    pnl_distribution = np.array(future_values) - current_portfolio_value.item()
    var_99 = np.percentile(pnl_distribution, 1)
    es_99 = pnl_distribution[pnl_distribution <= var_99].mean()

    print(f"Portfolio VaR (99%): ${var_99:,.2f}, ES (99%): ${es_99:,.2f}")
    
    # --- 压力测试 (重构逻辑) ---
    print("Re-running stress test with direct comparison...")
    # 1. 生成基准预测 (无压力)
    baseline_x0_hat = model.sample(start_condition.unsqueeze(0), device, eta=0.0).squeeze(0)
    baseline_delta_g = baseline_x0_hat[:, :, 1]
    baseline_sigma_surface = torch.exp(torch.clamp(g_t_surface + baseline_delta_g, -5.0, 5.0))

    # 2. 生成压力预测
    stress_factors = {'R_t': -0.10, 'gamma_t': 2.0}
    stressed_condition = start_condition.clone()
    stressed_condition[:, :, 2] = stress_factors['R_t']
    stressed_condition[:, :, 4] *= stress_factors['gamma_t']
    stressed_x0_hat = model.sample(stressed_condition.unsqueeze(0), device, eta=0.0).squeeze(0)
    stressed_delta_g = stressed_x0_hat[:, :, 1]
    stressed_sigma_surface = torch.exp(torch.clamp(g_t_surface + stressed_delta_g, -5.0, 5.0))

    # 3. 绘制对比图
    vmax = max(baseline_sigma_surface.cpu().numpy().max(), stressed_sigma_surface.cpu().numpy().max()) * 1.1
    plot_3d_volatility_surface(m_grid, tau_grid, baseline_sigma_surface.cpu().numpy(), "Predicted Surface (Baseline)", os.path.join(results_dir, "hypothetical_stress_baseline.png"), vmin=0, vmax=vmax)
    plot_3d_volatility_surface(m_grid, tau_grid, stressed_sigma_surface.cpu().numpy(), "Predicted Surface (Stressed)", os.path.join(results_dir, "hypothetical_stress_stressed.png"), vmin=0, vmax=vmax)
    print("Hypothetical stress test plots (direct comparison) saved.")

    # --- 2. 历史危机验证 (Historical Validation) ---
    print("\n--- 2. Performing Historical Crisis Validation ---")
    potential_crisis_dates = ["2020-03-16", "2020-03-12", "2020-03-09"]
    crisis_date_str = None
    for date_str in potential_crisis_dates:
        try:
            get_item_by_date(test_dataset, date_str)
            crisis_date_str = date_str
            print(f"Found valid historical crisis date: {crisis_date_str}")
            break
        except ValueError:
            continue
    
    if crisis_date_str is None:
        print("Warning: No suitable historical crisis date found. Skipping validation.")
        return

    condition_before, x0_crisis, _ = get_item_by_date(test_dataset, crisis_date_str)
    condition_before = condition_before.to(device)
    x0_crisis = x0_crisis.to(device)
    sigma_before_crisis = torch.exp(condition_before[:, :, 0])
    
    real_R_crisis = x0_crisis[0, 0, 0]
    sigma_crisis_real = torch.exp(condition_before[:, :, 0] + x0_crisis[:, :, 1])

    stressed_condition_hist = condition_before.clone()
    stressed_condition_hist[:, :, 2] = real_R_crisis
    
    # --- FIX: Set a fixed seed for reproducible evaluation ---
    print("Setting a fixed seed (42) for reproducible historical validation...")
    torch.manual_seed(42)
    # ---------------------------------------------------------
    sigma_crisis_predicted = torch.exp(condition_before[:, :, 0] + model.sample(stressed_condition_hist.unsqueeze(0), device, eta=0.0).squeeze(0)[:, :, 1])
    
    # --- 扩展定量评估指标 ---
    # 为了避免 MAPE 在真实值为零时出现问题，我们给分母加上一个极小值
    epsilon = 1e-8
    mape = torch.mean(torch.abs((sigma_crisis_predicted - sigma_crisis_real) / (sigma_crisis_real + epsilon))).item()
    
    # 计算 R-squared
    ss_tot = torch.sum((sigma_crisis_real - torch.mean(sigma_crisis_real))**2)
    ss_res = torch.sum((sigma_crisis_real - sigma_crisis_predicted)**2)
    r2_score = (1 - ss_res / ss_tot).item()

    mse = torch.mean((sigma_crisis_predicted - sigma_crisis_real)**2).item()
    mae = torch.mean(torch.abs(sigma_crisis_predicted - sigma_crisis_real)).item()
    print(f"\nHistorical Validation Quantitative Evaluation for {crisis_date_str}:")
    print(f"  Mean Squared Error (MSE):      {mse:.6f}")
    print(f"  Mean Absolute Error (MAE):     {mae:.6f}")
    print(f"  Mean Abs Percent Error (MAPE): {mape:.2%}")
    print(f"  R-squared (R²):                {r2_score:.6f}")

    vmax_hist = max(sigma_before_crisis.max(), sigma_crisis_real.max(), sigma_crisis_predicted.max()).cpu().item() * 1.05
    fig = plt.figure(figsize=(24, 7))
    # Panel 1
    ax1 = fig.add_subplot(131, projection='3d')
    # --- FIX: Use explicit grid variables ---
    T_grid, M_grid = np.meshgrid(tau_grid, m_grid)
    ax1.plot_surface(T_grid, M_grid, sigma_before_crisis.cpu().numpy(), cmap='viridis', vmin=0, vmax=vmax_hist)
    ax1.set_title(f'Actual (Day Before {crisis_date_str})')
    # Panel 2
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.plot_surface(T_grid, M_grid, sigma_crisis_predicted.cpu().numpy(), cmap='viridis', vmin=0, vmax=vmax_hist)
    ax2.set_title(f'Model Predicted ({crisis_date_str})')
    # Panel 3
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.plot_surface(T_grid, M_grid, sigma_crisis_real.cpu().numpy(), cmap='viridis', vmin=0, vmax=vmax_hist)
    ax3.set_title(f'Actual ({crisis_date_str})')
    
    for ax in [ax1, ax2, ax3]:
        ax.set_xlabel('Maturity'); ax.set_ylabel('Moneyness'); ax.set_zlabel('Volatility'); ax.invert_yaxis()
    
    save_path = os.path.join(results_dir, f"historical_validation_{crisis_date_str}.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Historical validation plot saved to {save_path}")

def evaluate_pathwise_simulation(test_dataloader, model, device, results_dir):
    """
    Performs a pathwise simulation for SPX Price with a 95% CI.
    Also plots a scatter comparison for the VIX-proxy.
    """
    print("\n--- Running Pathwise Simulation (SPX Price Path & VIX) ---")
    os.makedirs(results_dir, exist_ok=True)
    
    # --- 初始化路径 ---
    real_price_path = [100.0]
    sim_price_path = [100.0]
    sim_ci_lower = [100.0]
    sim_ci_upper = [100.0]
    
    real_vix_proxy_path = []
    sim_vix_proxy_path = [] # 单样本模拟
    
    dates = []

    print(f"Generating {PATH_SIM_SCENARIOS} scenarios for each test day to build paths...")
    with torch.no_grad():
        for condition_batch, x_0_real_batch, idx_batch in tqdm(test_dataloader, desc="Pathwise Simulation"):
            condition_batch = condition_batch.to(device)
            x_0_real_batch = x_0_real_batch.to(device)
            
            # 仅处理批次中的第一项以简化路径模拟
            condition_single = condition_batch[0].unsqueeze(0)
            x_0_real_single = x_0_real_batch[0].unsqueeze(0)
            date = test_dataloader.dataset.dates[idx_batch[0]+2]
            dates.append(date)

            # 1. 更新真实价格路径
            real_R_tplus1 = x_0_real_single[:, 0, 0, 0].cpu().item()
            real_price_path.append(real_price_path[-1] * np.exp(real_R_tplus1))

            # 2. 生成下一日价格分布
            condition_expanded = condition_single.repeat(PATH_SIM_SCENARIOS, 1, 1, 1)
            generated_batch = model.sample(
                condition_expanded, device, 
                num_steps=PATH_SIM_SAMPLING_STEPS, 
                eta=PATH_SIM_SAMPLING_ETA
            )
            
            # 计算价格分布
            sim_R_dist = generated_batch[:, 0, 0, 0].cpu().numpy()
            next_price_dist = sim_price_path[-1] * np.exp(sim_R_dist)
            
            # 计算分位数和中位数
            p_lower, p_median, p_upper = np.percentile(next_price_dist, [2.5, 50, 97.5])
            sim_ci_lower.append(p_lower)
            sim_price_path.append(p_median)
            sim_ci_upper.append(p_upper)
            
            # 3. VIX-Proxy (与之前类似，但现在是路径)
            g_t_real = condition_single[:, :, :, 0]
            delta_g_real = x_0_real_single[:, :, :, 1]
            sigma_real = torch.exp(g_t_real + delta_g_real)
            real_vix_proxy_path.append(torch.sqrt(torch.mean(sigma_real**2)).item())

            # 单样本 VIX 模拟
            g_t_sim = condition_single[:, :, :, 0]
            delta_g_sim_sample = generated_batch[0, :, :, 1] # 取第一个样本
            sigma_sim = torch.exp(g_t_sim + delta_g_sim_sample)
            sim_vix_proxy_path.append(torch.sqrt(torch.mean(sigma_sim**2)).item())

    # --- 绘图 ---
    day_index = pd.to_datetime(dates)

    # 1. SPX 价格路径与置信区间
    plt.figure(figsize=(14, 7))
    plt.plot(day_index, real_price_path[1:], label='Real SPX Price Path', color='red', lw=2)
    plt.plot(day_index, sim_price_path[1:], label='Simulated SPX Median Price', color='blue', lw=2)
    plt.fill_between(day_index, sim_ci_lower[1:], sim_ci_upper[1:], color='blue', alpha=0.2, label='Simulated 95% CI')
    plt.title('SPX Price Path Simulation')
    plt.xlabel('Date'); plt.ylabel('SPX Price (Indexed to 100)')
    plt.legend(); plt.grid(True, linestyle='--')
    plt.savefig(os.path.join(results_dir, "spx_price_path_simulation.png")); plt.close()

    # 2. VIX-Proxy 散点图
    plt.figure(figsize=(14, 7))
    plt.scatter(day_index, real_vix_proxy_path, label='Real VIX-Proxy', color='blue', s=8, alpha=0.7)
    plt.scatter(day_index, sim_vix_proxy_path, label='Simulated VIX-Proxy (1 sample/day)', color='orange', s=8, alpha=0.7)
    plt.title('VIX-Proxy Daily Simulation')
    plt.xlabel('Date'); plt.ylabel('VIX Proxy Value')
    plt.legend(); plt.grid(True, linestyle='--')
    plt.savefig(os.path.join(results_dir, "vix_proxy_scatter_simulation.png")); plt.close()
    
    print(f"Pathwise simulation finished. Plots saved to '{results_dir}'")

def evaluate_quantile_calibration(test_dataloader, model, device, results_dir):
    """
    计算并保存分位数超越率表格。
    """
    print("\n--- Running Quantile Calibration Assessment ---")
    print(f"Warning: This is computationally intensive and may take a while...")
    os.makedirs(results_dir, exist_ok=True)
    
    quantiles = [0.01, 0.025, 0.975, 0.99]
    n_scenarios = 1000 # 为每个时间点生成1000个场景以计算分位数
    
    # 定义要评估的变量
    variables_to_eval = {
        "SPX": lambda x0: x0[:, 0, 0, 0],
        "3-month ATM vol": lambda sigma: sigma[:, ATM_IDX, TAU_3M_IDX],
        "3-month OTM vol": lambda sigma: sigma[:, OTM_IDX, TAU_3M_IDX],
        "3-month ITM vol": lambda sigma: sigma[:, ITM_IDX, TAU_3M_IDX],
        "1-month ATM vol": lambda sigma: sigma[:, ATM_IDX, TAU_1M_IDX],
        "1-week ATM vol": lambda sigma: sigma[:, ATM_IDX, TAU_1W_IDX],
        "1-day ATM vol": lambda sigma: sigma[:, ATM_IDX, TAU_1D_IDX],
        "VIX": lambda sigma: torch.sqrt(torch.mean(sigma**2, dim=(1, 2)))
    }
    
    # 初始化超越次数计数器
    exceedance_counts = {var: {q: 0 for q in quantiles} for var in variables_to_eval}
    total_days = 0

    with torch.no_grad():
        for condition_batch, x0_real_batch, _ in tqdm(test_dataloader, desc="Quantile Calibration"):
            # 一次只处理一个时间点以避免内存问题
            condition, x0_real = condition_batch[0:1].to(device), x0_real_batch[0:1].to(device)
            total_days += 1
            
            # 为这个时间点生成 N 个场景
            condition_expanded = condition.repeat(n_scenarios, 1, 1, 1)
            generated_x0_dist = model.sample(condition_expanded, device, num_steps=50, eta=0.3)
            
            # 计算生成的 sigma 分布
            g_t = condition_expanded[:, :, :, 0]
            delta_g_dist = generated_x0_dist[:, :, :, 1]
            sigma_dist = torch.exp(g_t + delta_g_dist)
            
            # 计算真实的 sigma
            sigma_real = torch.exp(condition[..., 0] + x0_real[..., 1])

            # 对每个变量进行评估
            for var_name, extractor in variables_to_eval.items():
                if "vol" in var_name or "VIX" in var_name:
                    real_value = extractor(sigma_real).cpu().item()
                    pred_dist = extractor(sigma_dist).cpu().numpy()
                else: # SPX
                    real_value = extractor(x0_real).cpu().item()
                    pred_dist = extractor(generated_x0_dist).cpu().numpy()
                
                # 计算预测的分位数
                predicted_quantiles = np.percentile(pred_dist, [q * 100 for q in quantiles])
                
                # 检查超越情况
                for i, q in enumerate(quantiles):
                    if real_value < predicted_quantiles[i]:
                        exceedance_counts[var_name][q] += 1

    # 计算超越率
    exceedance_ratios = pd.DataFrame(exceedance_counts).T / total_days
    exceedance_ratios.columns = [f'{q:.3f}' for q in quantiles]
    
    print("\nExceedance Ratio Table (% of time Real Value < Predicted Quantile):")
    print(exceedance_ratios.to_string(float_format="%.2f%%"))
    
    save_path = os.path.join(results_dir, "quantile_exceedance_ratios.csv")
    exceedance_ratios.to_csv(save_path)
    print(f"\nQuantile calibration table saved to {save_path}")

def run_static_and_stylized_evaluation(model_path, results_dir):
    """Main function to run the combined static and stylized facts evaluation."""
    print("\n" + "="*50 + "\n      RUNNING STATIC & STYLIZED FACTS EVALUATION\n" + "="*50)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ARBITRAGE_DIR, exist_ok=True)
    os.makedirs(STYLED_FACTS_DIR, exist_ok=True)
    os.makedirs(STATIC_SHAPE_PCA_DIR, exist_ok=True)
    os.makedirs(SURFACE_ANALYSIS_DIR, exist_ok=True)
    os.makedirs(PATHWISE_SIM_DIR, exist_ok=True)
    os.makedirs(QUANTILE_CALIBRATION_DIR, exist_ok=True) # 创建新目录
    
    model = load_model(model_path, DEVICE)
    if model is None: return

    test_dataset = VolatilityDataset(
        csv_file=DATA_CSV_PATH, device=DEVICE, split='test', split_date=SPLIT_DATE,
        use_smoothing=True, force_rebuild=False
    )
    test_dataloader = DataLoader(test_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False)

    # --- 修正：进行一次样本生成，并正确分配真实和生成的数据 ---
    print("Generating a high-quality set of samples for all static evaluations...")
    real_samples, generated_samples = generate_samples_batch(
        model, test_dataloader, DEVICE, num_steps=HQ_SAMPLING_NUM_STEPS, eta=HQ_SAMPLING_ETA
    )
    
    # Calculate sigma surfaces from the correctly assigned samples
    gen_sigma = np.exp(generated_samples['g_t'] + generated_samples['delta_g'])
    real_sigma = np.exp(real_samples['g_t'] + real_samples['delta_g'])
    
    # --- 新增风险评估模块的子目录 ---
    RISK_STRESS_DIR = os.path.join(RESULTS_DIR, "6_Risk_and_Stress_Tests")

    # Run modular evaluations
    evaluate_arbitrage(gen_sigma, real_sigma, ARBITRAGE_DIR)
    evaluate_statistical_stylized_facts(generated_samples, real_samples, STYLED_FACTS_DIR)
    evaluate_static_shape_pca(gen_sigma, real_sigma, STATIC_SHAPE_PCA_DIR)
    visualize_surface_analysis(gen_sigma, real_sigma, SURFACE_ANALYSIS_DIR)
    evaluate_pathwise_simulation(test_dataloader, model, DEVICE, PATHWISE_SIM_DIR)
    evaluate_risk_and_stress_tests(model, test_dataset, DEVICE, RISK_STRESS_DIR)
    evaluate_quantile_calibration(test_dataloader, model, DEVICE, QUANTILE_CALIBRATION_DIR)
    
    print("\n" + "="*50 + "\n      MASTER EVALUATION FINISHED\n" + "="*50)
    print(f"All results and plots are saved in the subdirectories of '{results_dir}'.")

if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH_TO_EVALUATE):
        print(f"Error: Model file not found at '{MODEL_PATH_TO_EVALUATE}'.")
        print("Please update the MODEL_PATH_TO_EVALUATE constant in the script.")
    else:
        run_static_and_stylized_evaluation(model_path=MODEL_PATH_TO_EVALUATE, results_dir=RESULTS_DIR) 