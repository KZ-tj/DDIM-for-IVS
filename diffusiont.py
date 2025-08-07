import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os
import gc
from scipy.ndimage import gaussian_filter
from scipy.ndimage import median_filter
from matplotlib import font_manager
import random
import traceback
from scipy.stats import norm
import math

# 设置环境变量以解决OpenMP运行时冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 启用CUDA优化
torch.backends.cudnn.benchmark = True

# 固定网格
m_grid = np.array([0.6, 0.7, 0.8, 0.9, 0.95, 1, 1.05, 1.1, 1.2, 1.3, 1.4])
tau_grid = np.array([1/252, 1/52, 2/52, 1/12, 1/6, 1/4, 1/2, 3/4, 1])
M, T_dim = len(m_grid), len(tau_grid)  # 11, 9. Renamed T to T_dim to avoid conflict

# 设置中文字体支持
def set_chinese_font():
    """
    Sets up matplotlib rcParams. We are avoiding setting a specific font family
    to prevent 'findfont' errors on systems where the font is not installed.
    Matplotlib will fall back to its default sans-serif font.
    """
    try:
        plt.rcParams['axes.unicode_minus'] = False
        print("Skipping Chinese font setup to avoid errors. Using matplotlib default.")
    except Exception as e:
        print(f"Failed to set matplotlib rcParams: {e}")
    return None

# 设置全局字体
chinese_font = set_chinese_font()

# 新增：时间步编码模块
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# 定义二维高斯核函数
def gaussian_kernel(x, y, h1, h2):
    """
    x: moneyness 方向的距离
    y: tau 方向的距离
    h1: moneyness 方向的带宽
    h2: tau 方向的带宽
    """
    # 添加数值稳定性检查
    eps = 1e-10  # 防止除以零
    h1 = max(h1, eps)
    h2 = max(h2, eps)
    
    # 限制输入范围，防止exp溢出
    x_term = np.clip(x**2 / (2 * h1**2), -50, 50)
    y_term = np.clip(y**2 / (2 * h2**2), -50, 50)
    
    return np.exp(-(x_term + y_term)) / (2 * np.pi * h1 * h2)

# 平滑隐含波动率表面
def smooth_vol_surface(daily_data, m_grid, tau_grid, h1=0.002, h2=0.046):
    """
    daily_data: 每日数据 DataFrame，包含 Moneyness, Tau, Implied Volatility
    m_grid: 目标 moneyness 网格
    tau_grid: 目标 tau 网格
    h1: moneyness 方向的带宽
    h2: tau 方向的带宽
    """
    sigma_surface = np.zeros((len(m_grid), len(tau_grid)))
    
    # 检查数据量，如果数据量太少，可能无法有效平滑
    if len(daily_data) < 3:
        # 静默输出，减少日志
        # print(f"警告: 数据点太少 ({len(daily_data)})，可能无法有效平滑")
        return sigma_surface
    
    # 添加Vega列，如果不存在则使用1.0作为默认值
    if 'Vega' not in daily_data.columns:
        daily_data['Vega'] = 1.0
        # 静默输出，减少日志
        # print("注意: 未找到Vega列，使用均匀权重")
    
    # 获取数据值并进行预处理
    m_data = np.array(daily_data['Moneyness'].values, dtype=np.float32)
    tau_data = np.array(daily_data['Tau'].values, dtype=np.float32)
    vega_data = np.array(daily_data['Vega'].values, dtype=np.float32)
    sigma_data = np.array(daily_data['Implied Volatility'].values, dtype=np.float32)
    
    # 数据清洗
    valid_mask = ~(np.isnan(m_data) | np.isnan(tau_data) | np.isnan(vega_data) | np.isnan(sigma_data))
    m_data = m_data[valid_mask]
    tau_data = tau_data[valid_mask]
    vega_data = vega_data[valid_mask]
    sigma_data = sigma_data[valid_mask]
    
    # 限制数据范围
    sigma_data = np.clip(sigma_data, 0.01, 2.0)  # 限制波动率范围
    vega_data = np.clip(vega_data, 0.0, None)    # Vega不应为负
    
    # 向量化计算，提高效率
    for i, m in enumerate(m_grid):
        for j, tau in enumerate(tau_grid):
            # 计算距离
            m_dist = m - m_data
            tau_dist = tau - tau_data
            
            # 计算核函数权重
            kernel_weights = gaussian_kernel(m_dist, tau_dist, h1, h2)
            
            # Vega加权
            weights = vega_data * kernel_weights
            
            # 计算加权平均波动率
            sum_weights = np.sum(weights)
            if sum_weights > 1e-10:  # 添加数值稳定性检查
                sigma_surface[i, j] = np.sum(weights * sigma_data) / sum_weights
            else:
                # 如果权重和太小，使用最近邻插值
                idx = np.argmin(m_dist**2 + tau_dist**2)
                sigma_surface[i, j] = sigma_data[idx]
    
    # 最后的数值稳定性检查
    sigma_surface = np.clip(sigma_surface, 0.01, 2.0)
    
    return sigma_surface

# 数据集类
class VolatilityDataset(Dataset):
    def __init__(self, csv_file, device=torch.device("cpu"), cache_dir="dataset_cache", use_smoothing=True, split='train', split_date="2020-01-01", seed=None, force_rebuild=False):
        self.device = device
        self.use_smoothing = use_smoothing
        self.split = split
        self.split_date = split_date
        self.seed = seed

        if self.seed is not None:
            cache_dir = os.path.join(cache_dir, f"seed_{self.seed}")
            os.makedirs(cache_dir, exist_ok=True)
        
        cache_filename = f"volatility_dataset_{split}_{split_date.replace('-', '')}"
        if use_smoothing:
            cache_filename += "_smoothed"
        cache_filename += ".pt"

        if not force_rebuild and os.path.exists(cache_filename):
            print(f"从缓存加载{split}数据集: {cache_filename}")
            start_time = time.time()
            cache_data = torch.load(cache_filename, weights_only=False)
            
            self.g_list = cache_data['g_list']
            self.R_list = cache_data['R_list']
            self.gamma_list = cache_data['gamma_list']
            self.rf_list = cache_data.get('rf_list', [torch.tensor(0.0)] * len(self.g_list))
            self.dates = cache_data.get('dates', None)
            print(f"缓存加载完成，用时: {time.time() - start_time:.2f}秒")
            print(f"可用样本数量: {len(self)}")
            return
            
        if force_rebuild:
            print(f"检测到 force_rebuild=True，将忽略并覆盖现有缓存。")
            
        print(f"正在加载{split}数据集...")
        start_time = time.time()
        
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"找不到数据文件: {csv_file}")
            
        print(f"正在读取CSV文件: {csv_file}")
        try:
            df = pd.read_csv(csv_file)
            has_vega = 'Vega' in df.columns
        except Exception as e:
            print(f"读取CSV文件时出错: {e}")
            raise
        
        df['Trade Date'] = pd.to_datetime(df['Trade Date'])
        if split == 'train':
            df = df[df['Trade Date'] < self.split_date]
        else:
            df = df[df['Trade Date'] >= self.split_date]
        
        df['Moneyness'] = pd.to_numeric(df['Moneyness'], errors='coerce')
        df['Tau'] = pd.to_numeric(df['Tau'], errors='coerce')
        df['Implied Volatility'] = pd.to_numeric(df['Implied Volatility'], errors='coerce')
        df['log-return'] = pd.to_numeric(df['log-return'], errors='coerce')
        df['realized volatility'] = pd.to_numeric(df['realized volatility'], errors='coerce')
        df['risk_free_rate'] = pd.to_numeric(df['risk_free_rate'], errors='coerce')
        if has_vega:
            df['Vega'] = pd.to_numeric(df['Vega'], errors='coerce')
        
        df = df.dropna()
        self.dates = sorted(df['Trade Date'].unique())
        
        self.g_list, self.R_list, self.gamma_list, self.rf_list = [], [], [], []
        
        progress_bar = tqdm(self.dates, desc="处理交易日数据", ncols=100)
        
        for date in progress_bar:
            daily_data = df[df['Trade Date'] == date].copy()
            if len(daily_data) < 2:
                continue

            h1_dynamic, h2_dynamic = 0.002, 0.046 # Using fixed for simplicity, dynamic logic can be added back
            
            if self.use_smoothing:
                sigma_surface = smooth_vol_surface(daily_data, m_grid, tau_grid, h1_dynamic, h2_dynamic)
            else:
                sigma_surface = np.zeros((M, T_dim)) # Simplified non-smoothing logic
            
            if np.any(sigma_surface > 0):
                g_surface = np.log(np.maximum(sigma_surface, 1e-10))
                self.g_list.append(torch.tensor(g_surface, dtype=torch.float32))
                self.R_list.append(torch.tensor(daily_data['log-return'].iloc[0], dtype=torch.float32))
                self.gamma_list.append(torch.tensor(daily_data['realized volatility'].iloc[0], dtype=torch.float32))
                self.rf_list.append(torch.tensor(daily_data['risk_free_rate'].iloc[0], dtype=torch.float32))

        cache_data = {
            'g_list': self.g_list,
            'R_list': self.R_list,
            'gamma_list': self.gamma_list,
            'rf_list': self.rf_list,
            'dates': self.dates
        }
        torch.save(cache_data, cache_filename)
        print(f"数据集已缓存至: {cache_filename}")

    def __len__(self):
        # We need data for t, t-1, and t-2. So we must start from index t=2.
        # This means the number of samples is len(self.g_list) - 2.
        return len(self.g_list) - 2

    def __getitem__(self, idx):
        # Let idx map to the start of our sequence, so t-2 = idx
        t = idx + 2

        # --- Target x_0: Real change at time t ---
        # Target is (R_t, Δg_{t-1}) where Δg_{t-1} = g_t - g_{t-1}
        delta_g_t_minus_1 = self.g_list[t] - self.g_list[t-1]
        R_t = self.R_list[t]
        
        x_0 = torch.stack([
            R_t * torch.ones_like(self.g_list[0]),
            delta_g_t_minus_1
        ], dim=2)

        # --- Condition: All information known at the end of day t-1 ---
        g_t = self.g_list[t-1] # This is g_{t-1}
        g_t_minus_1 = self.g_list[t-2] # This is g_{t-2}
        
        R_t = self.R_list[t-1] # This is R_{t-1}
        R_t_minus_1 = self.R_list[t-2] # This is R_{t-2}
        
        gamma_t_minus_1 = self.gamma_list[t-1]
        r_t = self.rf_list[t-1] # This is r_{t-1}
        
        condition = torch.stack([
            g_t,
            g_t_minus_1,
            R_t * torch.ones_like(self.g_list[0]),
            R_t_minus_1 * torch.ones_like(self.g_list[0]),
            gamma_t_minus_1 * torch.ones_like(self.g_list[0]),
            r_t * torch.ones_like(self.g_list[0]),
        ], dim=2)
        
        # 返回索引以方便日期查找
        return condition, x_0, idx

# U-Net 模型
class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim=32):
        super(UNet, self).__init__()
        
        # 时间编码
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.GELU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        def conv_block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1),
                nn.ReLU(inplace=True)
            )
        
        # 时间投影层
        self.time_proj1 = nn.Linear(time_emb_dim, 64)
        self.time_proj2 = nn.Linear(time_emb_dim, 128)
        self.time_proj3 = nn.Linear(time_emb_dim, 64)

        # 下采样路径
        self.down1 = conv_block(in_channels, 64)
        self.pool = nn.MaxPool2d(2)
        self.down2 = conv_block(64, 128)
        
        # 上采样路径
        self.up = nn.Upsample(size=(11, 9), mode='bilinear', align_corners=True)
        self.conv_up = conv_block(128, 64)
        self.out = nn.Conv2d(128, out_channels, 1)

    def forward(self, x, t):
        # 时间编码
        time_emb = self.time_mlp(t)

        # 下采样路径
        x1 = self.down1(x)
        x1 = x1 + self.time_proj1(time_emb)[:, :, None, None]

        x2 = self.pool(x1)
        x2 = self.down2(x2)
        x2 = x2 + self.time_proj2(time_emb)[:, :, None, None]
        
        # 上采样路径
        x3 = self.up(x2)
        x3 = self.conv_up(x3)
        x3 = x3 + self.time_proj3(time_emb)[:, :, None, None]
        
        # 特征连接
        x = torch.cat([x1, x3], dim=1)
        return self.out(x)

    def add_noise(self, x_0, t):
        noise = torch.randn_like(x_0)
        alpha_bar_t = self.alpha_bar[t].view(-1, 1, 1, 1)
        
        # 添加数值稳定性检查
        alpha_bar_t = torch.clamp(alpha_bar_t, min=1e-10, max=1.0)
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(torch.clamp(1 - alpha_bar_t, min=1e-10))
        
        x_t = sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise
        return x_t, noise

    def sample(self, condition, device, num_steps=30, eta=0.5):  # 添加eta随机性控制参数
        """Using DDIM sampling with controlled stochasticity via eta parameter
        eta=0.0: 完全确定性过程（原始DDIM）
        eta=1.0: 完全随机过程（等同于DDPM）
        0<eta<1: 在确定性和随机性之间平衡
        """
        batch_size = condition.shape[0]
        # 移除开始采样过程的打印语句
        # print("开始采样过程...")
        # print(f"条件张量形状: {condition.shape}")
        # print(f"使用随机性参数 eta={eta} 的DDIM采样方法, 步数: {num_steps}")
        
        # 初始化随机噪声
        x_t = torch.randn(batch_size, M, T_dim, 2, device=device)
        x_t = torch.clamp(x_t, min=-4.0, max=4.0)  # 限制初始噪声范围
        # 移除初始噪声形状的打印语句
        # print(f"初始噪声形状: {x_t.shape}")
        
        # 使用更少的时间步骤进行采样
        # timesteps = torch.linspace(self.T-1, 0, num_steps+1).round().long().to(device) # <<< Original non-uniform (potentially due to rounding)
        # 使用 NumPy 生成均匀间隔的整数索引
        ts = np.linspace(0, self.T - 1, num_steps + 1).astype(int)[::-1].copy()
        timesteps = torch.from_numpy(ts).long().to(device)
        
        # 添加采样进度条，禁用描述以减少冗余
        with torch.no_grad():  # 不计算梯度以加速推理
            pbar = tqdm(range(num_steps), desc="DDIM采样", leave=False, ncols=80) # 添加 leave=False, ncols=80
            for i in pbar:
                # 获取当前时间步与下一时间步
                t = timesteps[i]
                t_prev = timesteps[i+1]
                t_tensor = torch.full((batch_size,), t, device=device)
                
                # 更新进度条信息
                pbar.set_postfix({'step': f't={t.item()}/{self.T}'}) # 保留这个用于显示步骤
                
                # 预测噪声
                epsilon = self(x_t, t_tensor, condition)
                
                # 获取需要的参数
                alpha_t = self.alpha[t]
                alpha_t_prev = self.alpha[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
                alpha_bar_t = self.alpha_bar[t]
                alpha_bar_t_prev = self.alpha_bar[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
                
                # 预测x_0
                x_0_pred = (x_t - torch.sqrt(1 - alpha_bar_t) * epsilon) / torch.sqrt(alpha_bar_t)
                
                # 应用平滑滤波器 - 增加频率，每3步应用一次平滑
                if i % 3 == 0 and i > 0:  # 从每5步改为每3步平滑一次
                    # 分离通道
                    r_channel = x_0_pred[:, :, :, 0].unsqueeze(1)  # [B, 1, 11, 9]
                    g_channel = x_0_pred[:, :, :, 1].unsqueeze(1)  # [B, 1, 11, 9]
                    
                    # 创建高斯平滑核
                    kernel_size = 3
                    sigma = 0.6  # 增加平滑强度从0.5到0.6
                    # 创建一维高斯核
                    grid = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2
                    gaussian = torch.exp(-grid**2 / (2 * sigma**2))
                    gaussian = gaussian / gaussian.sum()
                    # 创建二维高斯核
                    gaussian_kernel = gaussian.view(1, 1, -1) * gaussian.view(1, -1, 1)
                    gaussian_kernel = gaussian_kernel.expand(1, 1, kernel_size, kernel_size)
                    
                    # 应用平滑 (只平滑Δg部分)
                    pad = kernel_size // 2
                    g_channel_padded = F.pad(g_channel, (pad, pad, pad, pad), mode='reflect')
                    g_channel_smooth = F.conv2d(g_channel_padded, gaussian_kernel, groups=1)
                    
                    # 重新组合
                    x_0_pred = torch.cat([
                        r_channel.squeeze(1).unsqueeze(-1),
                        g_channel_smooth.squeeze(1).unsqueeze(-1)
                    ], dim=-1)
                
                # 限制范围
                x_0_pred = torch.clamp(x_0_pred, min=-10.0, max=10.0)
                
                # DDIM更新方程 - 添加随机性
                # 计算sigma_t参数 (控制随机性程度)
                sigma_t = eta * torch.sqrt((1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev))
                
                # 计算确定性部分
                coef1 = torch.sqrt(alpha_bar_t_prev)
                coef2 = torch.sqrt(1 - alpha_bar_t_prev - sigma_t**2)
                
                # 添加随机噪声
                noise = torch.randn_like(x_t) if eta > 0 else 0
                
                # 更新x_t，结合确定性部分和随机部分
                x_t_prev = coef1 * x_0_pred + coef2 * epsilon + sigma_t * noise
                
                # 更新x_t
                x_t = x_t_prev
                
                # 限制范围保持数值稳定性
                x_t = torch.clamp(x_t, min=-10.0, max=10.0)
        
        # 最终的平滑处理 - 使用多次平滑以获得更好的效果

        # print("应用最终平滑...") 
        for _ in range(1):  # 多次应用平滑
            # 分离通道
            r_channel = x_t[:, :, :, 0].unsqueeze(1)  # [B, 1, 11, 9]
            g_channel = x_t[:, :, :, 1].unsqueeze(1)  # [B, 1, 11, 9]
            
            # 创建平滑核
            kernel_size = 3
            sigma = 0.5  # 保持最终平滑强度
            # 创建一维高斯核
            grid = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2
            gaussian = torch.exp(-grid**2 / (2 * sigma**2))
            gaussian = gaussian / gaussian.sum()
            # 创建二维高斯核
            gaussian_kernel = gaussian.view(1, 1, -1) * gaussian.view(1, -1, 1)
            gaussian_kernel = gaussian_kernel.expand(1, 1, kernel_size, kernel_size)
            
            # 应用最终平滑
            pad = kernel_size // 2
            g_channel_padded = F.pad(g_channel, (pad, pad, pad, pad), mode='reflect')
            g_channel_smooth = F.conv2d(g_channel_padded, gaussian_kernel, groups=1)
            
            # 重新组合
            x_t = torch.cat([
                r_channel.squeeze(1).unsqueeze(-1),
                g_channel_smooth.squeeze(1).unsqueeze(-1)
            ], dim=-1)
        
        # 移除采样完成的打印语句
        # print("采样完成!")
        return x_t
    
    # 向量化的套利惩罚计算
    def compute_arbitrage_penalty_batch(self, sigma_batch, r=0.0):
        # sigma_batch has shape [batch_size, M, T]
        
        # 添加数值稳定性检查
        if torch.isnan(sigma_batch).any():
            sigma_batch = torch.nan_to_num(sigma_batch, nan=0.0)
        
        # 限制sigma的范围
        sigma = torch.clamp(sigma_batch, min=0.01, max=2.0)
        
        # m_tensor and tau_tensor will be broadcasted from [M, 1] and [1, T]
        m_tensor = self.m_tensor.to(self.device)
        tau_tensor = self.tau_tensor.to(self.device)

        # 重新形状 r 以便与 sigma 进行广播
        if isinstance(r, torch.Tensor) and r.dim() == 1:  # 如果 r 是一维张量 [batch_size]
            r = r.view(-1, 1, 1)  # 重新形状为 [batch_size, 1, 1]
        elif not isinstance(r, torch.Tensor):  # 如果 r 是浮点数
            r = torch.tensor(r, device=self.device, dtype=torch.float32)  # 转换为标量张量

        # 计算d1和d2时添加数值稳定性
        d1 = (-torch.log(m_tensor) + tau_tensor * (r + 0.5 * sigma**2)) / (sigma * torch.sqrt(tau_tensor))
        d2 = d1 - sigma * torch.sqrt(tau_tensor)
        
        # 限制d1和d2的范围
        d1 = torch.clamp(d1, min=-10.0, max=10.0)
        d2 = torch.clamp(d2, min=-10.0, max=10.0)
        
        # 使用torch实现的正态分布CDF
        cdf_d1 = 0.5 * (1 + torch.erf(d1 / torch.sqrt(torch.tensor(2.0, device=self.device))))
        cdf_d2 = 0.5 * (1 + torch.erf(d2 / torch.sqrt(torch.tensor(2.0, device=self.device))))
        
        # 计算期权价格, c has shape [batch_size, M, T]
        c = cdf_d1 - m_tensor * torch.exp(-r * tau_tensor) * cdf_d2
        
        # 计算套利惩罚时添加数值稳定性
        # p1: calendar spread. c(tau_j) should decrease with tau. dc/dtau should be < 0.
        p1 = torch.mean(torch.relu(self.tau_tensor[:, :-1] * (c[:, :, :-1] - c[:, :, 1:]) / (self.tau_tensor[:, 1:] - self.tau_tensor[:, :-1])))
        
        # p2: vertical spread. c(m_k) should decrease with m. dc/dm should be < 0.
        vertical_spread_gradient = (c[:, 1:, :] - c[:, :-1, :]) / (self.m_tensor[1:, :] - self.m_tensor[:-1, :])
        p2 = torch.mean(torch.relu(vertical_spread_gradient))
        
        # p3: butterfly spread. d^2c/dm^2 should be >= 0.
        dc_dm = (c[:, 1:, :] - c[:, :-1, :]) / (self.m_tensor[1:, :] - self.m_tensor[:-1, :]) # shape [B, M-1, T]
        term = dc_dm[:, :-1, :] - dc_dm[:, 1:, :] # shape [B, M-2, T], approx -d^2c/dm^2
        p3 = torch.mean(torch.relu(term))
        
        # Return the three penalties, averaged over the batch and grid
        return p1, p2, p3
    
    # 增强平滑度惩罚计算方法
    def compute_smoothness_penalty(self, g_batch):
        # g_batch shape: [batch_size, M, T]
        # 添加数值稳定性检查
        if torch.isnan(g_batch).any():
            g_batch = torch.nan_to_num(g_batch, nan=0.0)
        
        # 计算一阶导数
        dm_grad = (g_batch[:, 1:, :] - g_batch[:, :-1, :]) / self.dm
        dtau_grad = (g_batch[:, :, 1:] - g_batch[:, :, :-1]) / self.dtau
        
        # 限制梯度范围
        dm_grad = torch.clamp(dm_grad, min=-5.0, max=5.0)
        dtau_grad = torch.clamp(dtau_grad, min=-5.0, max=5.0)
        
        # 计算二阶导数 (增加平滑性)
        dm_grad2 = dm_grad[:, 1:, :] - dm_grad[:, :-1, :]  # 二阶导数
        dtau_grad2 = dtau_grad[:, :, 1:] - dtau_grad[:, :, :-1]  # 二阶导数

        # 计算三阶导数 (进一步增强平滑性)
        dm_grad3 = None
        dtau_grad3 = None
        if dm_grad2.shape[1] > 1:
            dm_grad3 = dm_grad2[:, 1:, :] - dm_grad2[:, :-1, :]  # 三阶导数
        if dtau_grad2.shape[2] > 1:
            dtau_grad3 = dtau_grad2[:, :, 1:] - dtau_grad2[:, :, :-1]  # 三阶导数
        
        # 一阶导数的L2范数 (mean over all dimensions: batch, M, T)
        Lm1 = torch.mean(dm_grad**2)
        Lτ1 = torch.mean(dtau_grad**2)
        
        # 二阶导数的L2范数
        Lm2 = torch.mean(dm_grad2**2) if dm_grad2.shape[1] > 0 else torch.tensor(0.0, device=self.device)
        Lτ2 = torch.mean(dtau_grad2**2) if dtau_grad2.shape[2] > 0 else torch.tensor(0.0, device=self.device)
        
        # 三阶导数的L2范数
        Lm3 = torch.mean(dm_grad3**2) if dm_grad3 is not None and dm_grad3.shape[1] > 0 else torch.tensor(0.0, device=self.device)
        Lτ3 = torch.mean(dtau_grad3**2) if dtau_grad3 is not None and dtau_grad3.shape[2] > 0 else torch.tensor(0.0, device=self.device)
        
        # 综合各阶导数惩罚，权重随阶数增加而减小
        # return Lm1 + 2.4 * Lm2 + 1 * Lm3, Lτ1 + 2.4 * Lτ2 + 1 * Lτ3 # Old return
        return Lm1, Lm2, Lm3, Lτ1, Lτ2, Lτ3 # New return: return individual components

# 波动率表面判别器
class VolatilityDiscriminator(nn.Module):
    def __init__(self, input_channels=2): # Reverted default to 2
        """
        用于区分真实与生成的波动率表面的判别器
        input_channels: 输入通道数，默认为2 (Δg + g_t)
        """
        super(VolatilityDiscriminator, self).__init__()
        print("初始化原始结构波动率表面判别器 (2 通道输入)...") # Updated print message
        
        def discriminator_block(in_channels, out_channels, kernel_size=3, stride=1, padding=1, normalize=True):
            """基本判别器模块: 卷积 + 归一化 + LeakyReLU"""
            layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not normalize)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)
        
        # 构建判别器网络 (恢复原始通道数)
        self.main = nn.Sequential(
            # 输入层: [batch, 2, 11, 9] # Note channel change
            discriminator_block(input_channels, 32, normalize=False),  # [batch, 32, 11, 9] 
            discriminator_block(32, 64, stride=2, padding=1),          # [batch, 64, 6, 5] 
            discriminator_block(64, 128, stride=1, padding=1),         # [batch, 128, 6, 5] 
            discriminator_block(128, 256, stride=2, padding=1),        # [batch, 256, 3, 3] 
            nn.Flatten(),                                              # [batch, 256*3*3]
            nn.Linear(256*3*3, 512),                                   # [batch, 512] 
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.3), # Keep removed dropout
            nn.Linear(512, 1),                                         # [batch, 1]
            nn.Sigmoid()                                               # 输出范围 [0, 1]
        )
        
        # 初始化权重
        self.apply(self._init_weights)
        print("原始结构判别器初始化完成") # Updated print message
        
    def _init_weights(self, m):
        """初始化网络权重"""
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0)
                
    def forward(self, x):
        """
        前向传播
        x: 拼接后的输入 [batch, 2, M, T], 通道 0 是 g_hat (或 real g_hat), 通道 1 是 g_t.
        返回: 真实概率 [batch, 1]
        """
        # --- Debug: Print input shape --- 
        # print(f"DEBUG Discriminator forward: input shape: {x.shape}") # <--- Commented out
        # ------------------------------
        return self.main(x) # Pass the 2-channel input directly
    
    def compute_gradient_penalty(self, real_g_hat, fake_g_hat, g_t):
        """
        计算梯度惩罚项 (WGAN-GP) - 插值整个判别器输入 (g_hat, g_t)
        real_g_hat: 真实的 g_hat [batch, M, T]
        fake_g_hat: 生成的 g_hat [batch, M, T]
        g_t: 对应的 g_t [batch, M, T]
        """
        batch_size = real_g_hat.size(0)
        device = real_g_hat.device

        # 1. 准备真实的和假的判别器输入 [batch, 2, M, T]
        real_input_disc = torch.cat([real_g_hat.unsqueeze(1), g_t.unsqueeze(1)], dim=1)
        fake_input_disc = torch.cat([fake_g_hat.unsqueeze(1), g_t.unsqueeze(1)], dim=1)

        # 2. 随机权重项 [batch, 1, 1, 1] - For 4D interpolation
        alpha = torch.rand(batch_size, 1, 1, 1, device=device)

        # 3. 插值整个输入样本 [batch, 2, M, T]
        interpolates_input = (alpha * real_input_disc + ((1 - alpha) * fake_input_disc)).requires_grad_(True)

        # 4. 判别器输出 [batch, 1]
        d_interpolates = self.forward(interpolates_input)

        # 5. 创建全1张量 [batch, 1]
        fake = torch.ones(d_interpolates.size(), device=device, requires_grad=False)

        # 6. 计算梯度 w.r.t. 插值输入
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates_input, # Gradient w.r.t. the whole interpolated input
            grad_outputs=fake,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0] # gradients shape: [batch, 2, M, T]

        # 7. 计算梯度惩罚
        gradients = gradients.view(batch_size, -1) # Shape: [batch, 2*M*T]
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()

        return gradient_penalty
    
    def evaluate_quality(self, generated_g_hat, g_t, real_g_hat=None):
        """
        评估生成的波动率表面质量 - 适用于 (g_hat, g_t) 输入
        generated_g_hat: 生成的 g_hat [batch, M, T]
        g_t: 对应的 g_t [batch, M, T]
        real_g_hat: 可选的真实 g_hat [batch, M, T]
        返回: 质量分数 (0-1), [可选] 相对分数
        """
        self.eval()
        with torch.no_grad():
            # 确保 batch size 匹配
            if generated_g_hat.shape[0] != g_t.shape[0]:
                 g_t = g_t.repeat(generated_g_hat.shape[0], 1, 1)

            # 准备生成样本的判别器输入 [batch, 2, M, T]
            # 原来的方式: gen_input = torch.cat([generated_g_hat.unsqueeze(1), g_t.unsqueeze(1)], dim=1)
            # 修正后的方式: 使用 stack 创建通道维度，然后 unsqueeze 添加 batch 维度
            gen_input = torch.stack([generated_g_hat, g_t], dim=0).unsqueeze(0) # Shape [1, 2, M, T]
            
            score = self.forward(gen_input).mean().item() # Error likely happens inside forward call

            # --- 处理 real_g_hat (如果提供) ---
            if real_g_hat is not None:
                if real_g_hat.shape[0] != g_t.shape[0]:
                    g_t_real = g_t.repeat(real_g_hat.shape[0], 1, 1)
                else:
                    g_t_real = g_t
                
                # 准备真实样本的判别器输入 [batch, 2, M, T]
                # 原来的方式: real_input = torch.cat([real_g_hat.unsqueeze(1), g_t_real.unsqueeze(1)], dim=1)
                # 修正后的方式:
                real_input = torch.stack([real_g_hat, g_t_real], dim=0).unsqueeze(0) # Shape [1, 2, M, T]
                real_score = self.forward(real_input).mean().item()
                
                # 相对分数
                relative_score = score / max(real_score, 1e-6) # Avoid division by zero
                return score, relative_score
            
            return score # 只返回生成样本的分数

# 扩散模型
class DiffusionModel(nn.Module):
    def __init__(self, device, T=2000, beta_start=1e-5, beta_end=0.01):
        super(DiffusionModel, self).__init__()
        print("初始化扩散模型...")
        # 输入通道数 = x_t(2) + condition(6) = 8
        self.model = UNet(in_channels=8, out_channels=2) # <--- 确保这里是 8
        self.T = T  # 使用传入的扩散步数
        self.device = device
        # 使用传入的 beta 参数
        self.beta = torch.linspace(beta_start, beta_end, self.T).to(device)
        self.alpha = 1 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)
        
        # 预计算用于套利和平滑惩罚的常量
        self.m_tensor = torch.tensor(m_grid, dtype=torch.float32, device=device)[:, None]  # (11, 1)
        self.tau_tensor = torch.tensor(tau_grid, dtype=torch.float32, device=device)[None, :]  # (1, 9)
        self.dm = torch.tensor(m_grid[1:] - m_grid[:-1], dtype=torch.float32, device=device)[:, None]  # (10, 1)
        self.dtau = torch.tensor(tau_grid[1:] - tau_grid[:-1], dtype=torch.float32, device=device)[None, :]  # (1, 8)
        
        print(f"模型初始化完成. 扩散步数: {self.T}, Beta范围: [{beta_start}, {beta_end}]")

    def forward(self, x_t, t, condition):
        # 仅在第一次通过时打印调试信息
        if not hasattr(self, 'debug_printed'):
            print(f"x_t形状: {x_t.shape}, condition形状: {condition.shape}")
            self.debug_printed = True
        
        # 正确处理维度
        # 1. 首先在最后一个维度上连接
        combined = torch.cat([x_t, condition], dim=3)  # Shape should be [batch, M, T, 8]
        
        # 2. 将channels维度移到第二个位置以符合卷积网络的期望格式 [batch, channels, height, width]
        combined = combined.permute(0, 3, 1, 2)  # Shape should be [batch, 8, M, T]
        
        # 3. 通过UNet
        output = self.model(combined, t)  # [batch_size, 2, M, T]
        
        # 4. 将输出转回原始格式
        output = output.permute(0, 2, 3, 1)  # [batch_size, M, T, 2]
        
        return output

    def add_noise(self, x_0, t):
        noise = torch.randn_like(x_0)
        alpha_bar_t = self.alpha_bar[t].view(-1, 1, 1, 1)
        
        # 添加数值稳定性检查
        alpha_bar_t = torch.clamp(alpha_bar_t, min=1e-10, max=1.0)
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(torch.clamp(1 - alpha_bar_t, min=1e-10))
        
        x_t = sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise
        return x_t, noise

    def sample(self, condition, device, num_steps=30, eta=0.5):  # 添加eta随机性控制参数
        """Using DDIM sampling with controlled stochasticity via eta parameter
        eta=0.0: 完全确定性过程（原始DDIM）
        eta=1.0: 完全随机过程（等同于DDPM）
        0<eta<1: 在确定性和随机性之间平衡
        """
        batch_size = condition.shape[0]
        # 移除开始采样过程的打印语句
        # print("开始采样过程...")
        # print(f"条件张量形状: {condition.shape}")
        # print(f"使用随机性参数 eta={eta} 的DDIM采样方法, 步数: {num_steps}")
        
        # 初始化随机噪声
        x_t = torch.randn(batch_size, M, T_dim, 2, device=device)
        x_t = torch.clamp(x_t, min=-4.0, max=4.0)  # 限制初始噪声范围
        # 移除初始噪声形状的打印语句
        # print(f"初始噪声形状: {x_t.shape}")
        
        # 使用更少的时间步骤进行采样
        # timesteps = torch.linspace(self.T-1, 0, num_steps+1).round().long().to(device) # <<< Original non-uniform (potentially due to rounding)
        # 使用 NumPy 生成均匀间隔的整数索引
        ts = np.linspace(0, self.T - 1, num_steps + 1).astype(int)[::-1].copy()
        timesteps = torch.from_numpy(ts).long().to(device)
        
        # 添加采样进度条，禁用描述以减少冗余
        with torch.no_grad():  # 不计算梯度以加速推理
            pbar = tqdm(range(num_steps), desc="DDIM采样", leave=False, ncols=80) # 添加 leave=False, ncols=80
            for i in pbar:
                # 获取当前时间步与下一时间步
                t = timesteps[i]
                t_prev = timesteps[i+1]
                t_tensor = torch.full((batch_size,), t, device=device)
                
                # 更新进度条信息
                pbar.set_postfix({'step': f't={t.item()}/{self.T}'}) # 保留这个用于显示步骤
                
                # 预测噪声
                epsilon = self(x_t, t_tensor, condition)
                
                # 获取需要的参数
                alpha_t = self.alpha[t]
                alpha_t_prev = self.alpha[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
                alpha_bar_t = self.alpha_bar[t]
                alpha_bar_t_prev = self.alpha_bar[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
                
                # 预测x_0
                x_0_pred = (x_t - torch.sqrt(1 - alpha_bar_t) * epsilon) / torch.sqrt(alpha_bar_t)
                
                # 应用平滑滤波器 - 增加频率，每3步应用一次平滑
                if i % 3 == 0 and i > 0:  # 从每5步改为每3步平滑一次
                    # 分离通道
                    r_channel = x_0_pred[:, :, :, 0].unsqueeze(1)  # [B, 1, 11, 9]
                    g_channel = x_0_pred[:, :, :, 1].unsqueeze(1)  # [B, 1, 11, 9]
                    
                    # 创建高斯平滑核
                    kernel_size = 3
                    sigma = 0.6  # 增加平滑强度从0.5到0.6
                    # 创建一维高斯核
                    grid = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2
                    gaussian = torch.exp(-grid**2 / (2 * sigma**2))
                    gaussian = gaussian / gaussian.sum()
                    # 创建二维高斯核
                    gaussian_kernel = gaussian.view(1, 1, -1) * gaussian.view(1, -1, 1)
                    gaussian_kernel = gaussian_kernel.expand(1, 1, kernel_size, kernel_size)
                    
                    # 应用平滑 (只平滑Δg部分)
                    pad = kernel_size // 2
                    g_channel_padded = F.pad(g_channel, (pad, pad, pad, pad), mode='reflect')
                    g_channel_smooth = F.conv2d(g_channel_padded, gaussian_kernel, groups=1)
                    
                    # 重新组合
                    x_0_pred = torch.cat([
                        r_channel.squeeze(1).unsqueeze(-1),
                        g_channel_smooth.squeeze(1).unsqueeze(-1)
                    ], dim=-1)
                
                # 限制范围
                x_0_pred = torch.clamp(x_0_pred, min=-10.0, max=10.0)
                
                # DDIM更新方程 - 添加随机性
                # 计算sigma_t参数 (控制随机性程度)
                sigma_t = eta * torch.sqrt((1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev))
                
                # 计算确定性部分
                coef1 = torch.sqrt(alpha_bar_t_prev)
                coef2 = torch.sqrt(1 - alpha_bar_t_prev - sigma_t**2)
                
                # 添加随机噪声
                noise = torch.randn_like(x_t) if eta > 0 else 0
                
                # 更新x_t，结合确定性部分和随机部分
                x_t_prev = coef1 * x_0_pred + coef2 * epsilon + sigma_t * noise
                
                # 更新x_t
                x_t = x_t_prev
                
                # 限制范围保持数值稳定性
                x_t = torch.clamp(x_t, min=-10.0, max=10.0)
        
        # 最终的平滑处理 - 使用多次平滑以获得更好的效果

        # print("应用最终平滑...") 
        for _ in range(1):  # 多次应用平滑
            # 分离通道
            r_channel = x_t[:, :, :, 0].unsqueeze(1)  # [B, 1, 11, 9]
            g_channel = x_t[:, :, :, 1].unsqueeze(1)  # [B, 1, 11, 9]
            
            # 创建平滑核
            kernel_size = 3
            sigma = 0.5  # 保持最终平滑强度
            # 创建一维高斯核
            grid = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2
            gaussian = torch.exp(-grid**2 / (2 * sigma**2))
            gaussian = gaussian / gaussian.sum()
            # 创建二维高斯核
            gaussian_kernel = gaussian.view(1, 1, -1) * gaussian.view(1, -1, 1)
            gaussian_kernel = gaussian_kernel.expand(1, 1, kernel_size, kernel_size)
            
            # 应用最终平滑
            pad = kernel_size // 2
            g_channel_padded = F.pad(g_channel, (pad, pad, pad, pad), mode='reflect')
            g_channel_smooth = F.conv2d(g_channel_padded, gaussian_kernel, groups=1)
            
            # 重新组合
            x_t = torch.cat([
                r_channel.squeeze(1).unsqueeze(-1),
                g_channel_smooth.squeeze(1).unsqueeze(-1)
            ], dim=-1)
        
        # 移除采样完成的打印语句
        # print("采样完成!")
        return x_t
    
    # 向量化的套利惩罚计算
    def compute_arbitrage_penalty_batch(self, sigma_batch, r=0.0):
        # sigma_batch has shape [batch_size, M, T]
        
        # 添加数值稳定性检查
        if torch.isnan(sigma_batch).any():
            sigma_batch = torch.nan_to_num(sigma_batch, nan=0.0)
        
        # 限制sigma的范围
        sigma = torch.clamp(sigma_batch, min=0.01, max=2.0)
        
        # m_tensor and tau_tensor will be broadcasted from [M, 1] and [1, T]
        m_tensor = self.m_tensor.to(self.device)
        tau_tensor = self.tau_tensor.to(self.device)

        # 重新形状 r 以便与 sigma 进行广播
        if isinstance(r, torch.Tensor) and r.dim() == 1:  # 如果 r 是一维张量 [batch_size]
            r = r.view(-1, 1, 1)  # 重新形状为 [batch_size, 1, 1]
        elif not isinstance(r, torch.Tensor):  # 如果 r 是浮点数
            r = torch.tensor(r, device=self.device, dtype=torch.float32)  # 转换为标量张量

        # 计算d1和d2时添加数值稳定性
        d1 = (-torch.log(m_tensor) + tau_tensor * (r + 0.5 * sigma**2)) / (sigma * torch.sqrt(tau_tensor))
        d2 = d1 - sigma * torch.sqrt(tau_tensor)
        
        # 限制d1和d2的范围
        d1 = torch.clamp(d1, min=-10.0, max=10.0)
        d2 = torch.clamp(d2, min=-10.0, max=10.0)
        
        # 使用torch实现的正态分布CDF
        cdf_d1 = 0.5 * (1 + torch.erf(d1 / torch.sqrt(torch.tensor(2.0, device=self.device))))
        cdf_d2 = 0.5 * (1 + torch.erf(d2 / torch.sqrt(torch.tensor(2.0, device=self.device))))
        
        # 计算期权价格, c has shape [batch_size, M, T]
        c = cdf_d1 - m_tensor * torch.exp(-r * tau_tensor) * cdf_d2
        
        # 计算套利惩罚时添加数值稳定性
        # p1: calendar spread. c(tau_j) should decrease with tau. dc/dtau should be < 0.
        p1 = torch.mean(torch.relu(self.tau_tensor[:, :-1] * (c[:, :, :-1] - c[:, :, 1:]) / (self.tau_tensor[:, 1:] - self.tau_tensor[:, :-1])))
        
        # p2: vertical spread. c(m_k) should decrease with m. dc/dm should be < 0.
        vertical_spread_gradient = (c[:, 1:, :] - c[:, :-1, :]) / (self.m_tensor[1:, :] - self.m_tensor[:-1, :])
        p2 = torch.mean(torch.relu(vertical_spread_gradient))
        
        # p3: butterfly spread. d^2c/dm^2 should be >= 0.
        dc_dm = (c[:, 1:, :] - c[:, :-1, :]) / (self.m_tensor[1:, :] - self.m_tensor[:-1, :]) # shape [B, M-1, T]
        term = dc_dm[:, :-1, :] - dc_dm[:, 1:, :] # shape [B, M-2, T], approx -d^2c/dm^2
        p3 = torch.mean(torch.relu(-term))
        
        # Return the three penalties, averaged over the batch and grid
        return p1, p2, p3
    
    # 增强平滑度惩罚计算方法
    def compute_smoothness_penalty(self, g_batch):
        # g_batch shape: [batch_size, M, T]
        # 添加数值稳定性检查
        if torch.isnan(g_batch).any():
            g_batch = torch.nan_to_num(g_batch, nan=0.0)
        
        # 计算一阶导数
        dm_grad = (g_batch[:, 1:, :] - g_batch[:, :-1, :]) / self.dm
        dtau_grad = (g_batch[:, :, 1:] - g_batch[:, :, :-1]) / self.dtau
        
        # 限制梯度范围
        dm_grad = torch.clamp(dm_grad, min=-5.0, max=5.0)
        dtau_grad = torch.clamp(dtau_grad, min=-5.0, max=5.0)
        
        # 计算二阶导数 (增加平滑性)
        dm_grad2 = dm_grad[:, 1:, :] - dm_grad[:, :-1, :]  # 二阶导数
        dtau_grad2 = dtau_grad[:, :, 1:] - dtau_grad[:, :, :-1]  # 二阶导数

        # 计算三阶导数 (进一步增强平滑性)
        dm_grad3 = None
        dtau_grad3 = None
        if dm_grad2.shape[1] > 1:
            dm_grad3 = dm_grad2[:, 1:, :] - dm_grad2[:, :-1, :]  # 三阶导数
        if dtau_grad2.shape[2] > 1:
            dtau_grad3 = dtau_grad2[:, :, 1:] - dtau_grad2[:, :, :-1]  # 三阶导数
        
        # 一阶导数的L2范数 (mean over all dimensions: batch, M, T)
        Lm1 = torch.mean(dm_grad**2)
        Lτ1 = torch.mean(dtau_grad**2)
        
        # 二阶导数的L2范数
        Lm2 = torch.mean(dm_grad2**2) if dm_grad2.shape[1] > 0 else torch.tensor(0.0, device=self.device)
        Lτ2 = torch.mean(dtau_grad2**2) if dtau_grad2.shape[2] > 0 else torch.tensor(0.0, device=self.device)
        
        # 三阶导数的L2范数
        Lm3 = torch.mean(dm_grad3**2) if dm_grad3 is not None and dm_grad3.shape[1] > 0 else torch.tensor(0.0, device=self.device)
        Lτ3 = torch.mean(dtau_grad3**2) if dtau_grad3 is not None and dtau_grad3.shape[2] > 0 else torch.tensor(0.0, device=self.device)
        
        # 综合各阶导数惩罚，权重随阶数增加而减小
        # return Lm1 + 2.4 * Lm2 + 1 * Lm3, Lτ1 + 2.4 * Lτ2 + 1 * Lτ3 # Old return
        return Lm1, Lm2, Lm3, Lτ1, Lτ2, Lτ3 # New return: return individual components

# --- 新增评估指标函数 ---
def quantify_arbitrage_violations(sigma, m_tensor, tau_tensor, device, r=0.0, epsilon=1e-8):
    """
    量化给定波动率曲面的无套利违规程度。
    可以处理单个曲面 [M, T] 或一批曲面 [B, M, T]。

    Args:
        sigma (torch.Tensor): 单个或一批波动率曲面.
        m_tensor (torch.Tensor): Moneyness 网格张量 [M, 1].
        tau_tensor (torch.Tensor): Time to Maturity 网格张量 [1, T].
        device (torch.device): 计算设备.
        r (float): 无风险利率.
        epsilon (float): 用于比较的小阈值，避免浮点误差.

    Returns:
        dict or list[dict]: 单个字典或字典列表，包含各种套利违规指标。
    """
    sigma = sigma.to(device)
    m_tensor = m_tensor.to(device)
    tau_tensor = tau_tensor.to(device)

    is_batch = sigma.dim() == 3
    if not is_batch:
        sigma = sigma.unsqueeze(0)  # [1, M, T]

    batch_size = sigma.shape[0]

    # 确保 sigma 在合理范围内
    sigma = torch.clamp(sigma, min=0.01, max=2.0)
    
    # --- 计算期权价格 c [B, M, T] ---
    sqrt_tau = torch.sqrt(torch.clamp(tau_tensor, min=epsilon))
    log_m = torch.log(torch.clamp(m_tensor, min=epsilon))
    sigma_sq = sigma**2

    d1 = (-log_m + tau_tensor * (r + 0.5 * sigma_sq)) / (sigma * sqrt_tau + epsilon)
    d2 = d1 - sigma * sqrt_tau
    
    d1 = torch.clamp(d1, min=-10.0, max=10.0)
    d2 = torch.clamp(d2, min=-10.0, max=10.0)
    
    cdf_d1 = 0.5 * (1 + torch.erf(d1 / torch.sqrt(torch.tensor(2.0, device=device))))
    cdf_d2 = 0.5 * (1 + torch.erf(d2 / torch.sqrt(torch.tensor(2.0, device=device))))
    
    c = cdf_d1 - m_tensor * torch.exp(-r * tau_tensor) * cdf_d2
    
    # --- 计算违规 (批量) --- 
    # 1. 日历价差 (Calendar Spread)
    total_variance = sigma_sq * tau_tensor  # [B, M, T]
    calendar_diff = total_variance[:, :, :-1] - total_variance[:, :, 1:]  # [B, M, T-1]
    calendar_mask = calendar_diff > epsilon
    calendar_violations = torch.sum(calendar_mask, dim=(-2, -1)) # [B]
    calendar_magnitude = torch.sum(torch.relu(calendar_diff), dim=(-2, -1)) # [B]
    total_calendar_points = calendar_mask.shape[-2] * calendar_mask.shape[-1]

    # 2. 垂直价差 (Vertical Spread)
    vertical_diff = c[:, 1:, :] - c[:, :-1, :]  # [B, M-1, T]
    vertical_mask = vertical_diff > epsilon
    vertical_violations = torch.sum(vertical_mask, dim=(-2, -1)) # [B]
    vertical_magnitude = torch.sum(torch.relu(vertical_diff), dim=(-2, -1)) # [B]
    total_vertical_points = vertical_mask.shape[-2] * vertical_mask.shape[-1]

    # 3. 蝶式价差 (Butterfly Spread)
    dm = m_tensor[1:] - m_tensor[:-1]  # [M-1, 1]
    dc = c[:, 1:, :] - c[:, :-1, :]   # [B, M-1, T]
    
    deriv1 = dc[:, :-1, :] / dm[:-1, :]  # [B, M-2, T]
    deriv2 = dc[:, 1:, :] / dm[1:, :]    # [B, M-2, T]
    butterfly_diff = deriv1 - deriv2  # Should be <= 0
    butterfly_mask = butterfly_diff > epsilon
    butterfly_violations = torch.sum(butterfly_mask, dim=(-2, -1)) # [B]
    butterfly_magnitude = torch.sum(torch.relu(butterfly_diff), dim=(-2, -1)) # [B]
    total_butterfly_points = butterfly_mask.shape[-2] * butterfly_mask.shape[-1]
    
    # --- 组装结果 ---
    results_list = []
    for i in range(batch_size):
        results = {
            'calendar_violation_rate': calendar_violations[i].item() / total_calendar_points if total_calendar_points > 0 else 0,
            'vertical_violation_rate': vertical_violations[i].item() / total_vertical_points if total_vertical_points > 0 else 0,
            'butterfly_violation_rate': butterfly_violations[i].item() / total_butterfly_points if total_butterfly_points > 0 else 0,
            'avg_calendar_violation_magnitude': calendar_magnitude[i].item() / calendar_violations[i].item() if calendar_violations[i].item() > 0 else 0,
            'avg_vertical_violation_magnitude': vertical_magnitude[i].item() / vertical_violations[i].item() if vertical_violations[i].item() > 0 else 0,
            'avg_butterfly_violation_magnitude': butterfly_magnitude[i].item() / butterfly_violations[i].item() if butterfly_violations[i].item() > 0 else 0,
            'calendar_violation_count': calendar_violations[i].item(),
            'vertical_violation_count': vertical_violations[i].item(),
            'butterfly_violation_count': butterfly_violations[i].item(),
        }
        results_list.append(results)
    
    return results_list if is_batch else results_list[0]

def calculate_shape_statistics(sigma, m_grid, tau_grid):
    """
    计算给定波动率曲面的形状统计量。
    可以处理单个曲面 [M, T] 或一批曲面 [B, M, T]。

    Args:
        sigma (np.ndarray or torch.Tensor): 单个或一批波动率曲面.
        m_grid (np.ndarray): Moneyness 网格 [M].
        tau_grid (np.ndarray): Time to Maturity 网格 [T].

    Returns:
        dict or list[dict]: 单个字典或字典列表，包含形状统计量。
    """
    if isinstance(sigma, torch.Tensor):
        sigma = sigma.detach().cpu().numpy()

    is_batch = sigma.ndim == 3
    if not is_batch:
        sigma = np.expand_dims(sigma, axis=0)  # [1, M, T]

    # 找到 m=0.8, 1.0, 1.2 对应的索引
    try:
        idx_08 = np.where(np.isclose(m_grid, 0.8))[0][0]
        idx_10 = np.where(np.isclose(m_grid, 1.0))[0][0]
        idx_12 = np.where(np.isclose(m_grid, 1.2))[0][0]
    except IndexError:
        print("错误: 无法在 m_grid 中找到 0.8, 1.0 或 1.2。检查 m_grid 定义。")
        nan_result = {
            'atm_vol_term_structure': np.full(len(tau_grid), np.nan),
            'skew': np.full(len(tau_grid), np.nan),
            'convexity': np.full(len(tau_grid), np.nan)
        }
        return [nan_result] * sigma.shape[0] if is_batch else nan_result

    # ATM 期限结构 [B, T]
    atm_vol_term_structure = sigma[:, idx_10, :]

    # Skew 和 Convexity (批量计算)
    skew = sigma[:, idx_08, :] - sigma[:, idx_12, :]  # [B, T]
    convexity = (sigma[:, idx_08, :] + sigma[:, idx_12, :]) / 2 - sigma[:, idx_10, :]  # [B, T]
        
    results_list = []
    for i in range(sigma.shape[0]):
        results_list.append({
            'atm_vol_term_structure': atm_vol_term_structure[i],
            'skew': skew[i],
            'convexity': convexity[i]
        })
        
    return results_list if is_batch else results_list[0]

# --- 结束新增评估指标函数 ---

# 绘图函数中使用英文替代中文，避免字体问题
def plot_volatility_comparison(sigma_t_plus_1, sigma_t_plus_1_smooth, sigma_t_plus_1_edge_preserving, final_sigma, save_path=None):
    """使用英文标签绘制波动率比较图"""
    fig, ax = plt.subplots(2, 2, figsize=(16, 10)) # 创建 fig 和 ax
    
    im1 = ax[0, 0].imshow(sigma_t_plus_1, extent=[tau_grid[0], tau_grid[-1], m_grid[0], m_grid[-1]], aspect='auto')
    fig.colorbar(im1, ax=ax[0, 0], label="Original Volatility")
    ax[0, 0].set_title("Original Generated Surface")
    ax[0, 0].set_xlabel("Time to Maturity")
    ax[0, 0].set_ylabel("Moneyness")

    im2 = ax[0, 1].imshow(sigma_t_plus_1_smooth, extent=[tau_grid[0], tau_grid[-1], m_grid[0], m_grid[-1]], aspect='auto')
    fig.colorbar(im2, ax=ax[0, 1], label="Basic Smoothed Volatility")
    ax[0, 1].set_title("Basic Gaussian Smoothing")
    ax[0, 1].set_xlabel("Time to Maturity")
    ax[0, 1].set_ylabel("Moneyness")

    im3 = ax[1, 0].imshow(sigma_t_plus_1_edge_preserving, extent=[tau_grid[0], tau_grid[-1], m_grid[0], m_grid[-1]], aspect='auto')
    fig.colorbar(im3, ax=ax[1, 0], label="Edge-preserving Smoothed")
    ax[1, 0].set_title("Edge-preserving Smoothing")
    ax[1, 0].set_xlabel("Time to Maturity")
    ax[1, 0].set_ylabel("Moneyness")

    im4 = ax[1, 1].imshow(final_sigma, extent=[tau_grid[0], tau_grid[-1], m_grid[0], m_grid[-1]], aspect='auto')
    fig.colorbar(im4, ax=ax[1, 1], label="Final Smoothed Volatility")
    ax[1, 1].set_title("Hybrid Smoothing Result")
    ax[1, 1].set_xlabel("Time to Maturity")
    ax[1, 1].set_ylabel("Moneyness")

    plt.tight_layout()
    # 如果提供了保存路径，则保存图像
    if save_path:
        try:
            plt.savefig(save_path, dpi=300)
            print(f"Smoothing comparison image saved to: {save_path}")
        except Exception as e:
            print(f"保存平滑比较图失败: {e}")
        finally:
            plt.close(fig) # 无论是否成功保存，都关闭图形
    
    return fig, ax # 返回 fig 和 ax 对象

# 添加3D绘图函数，使用英文标签
def plot_3d_volatility_surface(m_grid, tau_grid, surface_data, title="Volatility Surface", save_path=None, vmin=0.0, vmax=1.0, cmap='viridis', elev=30, azim=225):
    """绘制一个3D波动率曲面图，坐标轴为 X=Time to Maturity, Y=Moneyness."""
    if not isinstance(m_grid, np.ndarray) or not isinstance(tau_grid, np.ndarray) or not isinstance(surface_data, np.ndarray):
        print("Error: m_grid, tau_grid, and surface_data must be NumPy arrays.")
        return None, None # Return None tuple on error
    if m_grid.ndim != 1 or tau_grid.ndim != 1:
        print("Error: m_grid and tau_grid must be 1D arrays.")
        return None, None # Return None tuple on error
    if surface_data.ndim != 2:
        print(f"Error: surface_data must be a 2D array, but got shape {surface_data.shape}")
        return None, None # Return None tuple on error

    # Create meshgrid - use 'xy' indexing for standard plotting convention
    # T_grid (X) will have shape (len(m_grid), len(tau_grid))
    # M_grid (Y) will have shape (len(m_grid), len(tau_grid))
    T_grid, M_grid = np.meshgrid(tau_grid, m_grid, indexing='xy') # Swapped axes, using 'xy' indexing

    # Ensure surface_data has the correct shape (M, T) matching M_grid and T_grid
    expected_shape = (len(m_grid), len(tau_grid))
    if surface_data.shape != expected_shape:
        # Try transposing if the shape is (T, M)
        if surface_data.shape == expected_shape[::-1]:
            print(f"Warning: surface_data shape {surface_data.shape} doesn't match grid {expected_shape}. Transposing.")
            surface_data = surface_data.T 
        else:
            print(f"Error: surface_data shape {surface_data.shape} is incompatible with grid {expected_shape}.")
            return None, None # Return None tuple on error

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # --- Plotting (Axes swapped) ---
    # Now X=Time to Maturity, Y=Moneyness
    surf = ax.plot_surface(T_grid, M_grid, surface_data, cmap=cmap, vmin=vmin, vmax=vmax, rstride=1, cstride=1, alpha=0.8, linewidth=0.1, antialiased=True, edgecolors='k') # Swapped T_grid and M_grid

    # --- Remove Contour Plot --- 
    # contour = ax.contourf(T_grid, M_grid, surface_data, zdir='z', offset=np.nanmin(surface_data) - (vmax-vmin)*0.1, cmap=cmap, vmin=vmin, vmax=vmax, levels=15, alpha=0.7)

    # Add color bar which maps values to colors.
    fig.colorbar(surf, shrink=0.5, aspect=5, pad=0.1)

    # --- Axis Labels (Swapped) ---
    ax.set_xlabel('Time to Maturity (tau)') # Swapped label
    ax.set_ylabel('Moneyness (m)')      # Swapped label
    ax.set_zlabel('Volatility (sigma)')

    # --- Axis Limits (Swapped) ---
    ax.set_xlim(tau_grid[0], tau_grid[-1]) # Swapped limits
    ax.set_ylim(m_grid[0], m_grid[-1])   # Swapped limits
    ax.set_zlim(np.nanmin(surface_data) - (vmax-vmin)*0.1, np.nanmax(surface_data) + (vmax-vmin)*0.1)

    # --- Re-invert Y axis as requested --- # Updated comment
    ax.invert_yaxis() # Uncommented axis inversion as Y is now Moneyness and user requested inversion

    ax.set_title(title, fontsize=16, pad=20)

    # --- Adjust View Angle --- 
    ax.view_init(elev=elev, azim=azim) # Use function arguments, default azim is now 225

    plt.tight_layout()

    if save_path:
        try:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved 3D plot to {save_path}")
        except Exception as e:
            print(f"Error saving 3D plot to {save_path}: {e}")
    else:
        plt.show()

    # Return fig, ax before closing
    fig_ax_tuple = (fig, ax)
    plt.close(fig)
    return fig_ax_tuple

# 训练函数
def train(model, discriminator, dataloader, val_dataloader, epochs, device, save_interval=5,
          best_model_save_path="best_volatility_diffusion_model.pth",
          checkpoint_save_prefix="volatility_diffusion_model_epoch_",
          # --- Optimizer & Scheduler Params ---
          lr_G = 1e-5, max_lr_G = 1e-4, weight_decay_G = 1e-4,
          lr_D = 2e-5, max_lr_D = 2e-4, weight_decay_D = 1e-4,
          scheduler_pct_start = 0.2, scheduler_div_factor = 10.0, scheduler_final_div_factor = 10.0,
          # --- Loss Weights & Training Params ---
          initial_calendar_weight=0.0001, target_calendar_weight=0.050, # <<< Increased target arb weight
          initial_vertical_weight=0.0001, target_vertical_weight=0.050, # <<< Increased target arb weight
          initial_butterfly_weight=0.0001, target_butterfly_weight=0.050, # <<< Reverted butterfly weight
          initial_smooth_weight=0.0001, target_smooth_weight=0.0008, # Kept moderate smoothness
          # --- NEW: Weighted Loss Params ---
          use_weighted_loss=True,
          extreme_return_threshold=0.03, # 3% daily return
          extreme_event_weight=5.0,
          # --- Add Smoothness Coefficients as parameters ---
          smooth_coef_order1=1.0, smooth_coef_order2=2.5, smooth_coef_order3=1.0,
          # --------------------------------------------
          gan_loss_weight = 0.3,
          gp_weight = 10.0, # Gradient penalty weight for WGAN-GP
          val_arb_penalty_scale = 1, # Kept arb penalty in validation loss
          weight_transition_epochs=50, # <<< Shortened transition period
          # --- Training Process Params ---
          patience_limit=10,
          gradient_accumulation_steps = 2,
          clip_norm_G = 0.5, clip_norm_D = 1.0,
          disc_train_ratio = 0.8, # Ratio of batches to train discriminator
          USE_DISCRIMINATOR=False):
    print("开始训练过程...")
    print(f"使用判别器: {'是' if USE_DISCRIMINATOR else '否'}") # 打印开关状态
    total_start_time = time.time()
    
    # Define smoothness coefficients used in this run (for logging)
    # *** Coefficients are now passed as arguments ***
    # smooth_coef_order1 = 1.0
    # smooth_coef_order2 = 2.5 # Example value, adjust as needed
    # smooth_coef_order3 = 1.0
    print(f"使用的平滑系数 (阶数 1, 2, 3): {smooth_coef_order1}, {smooth_coef_order2}, {smooth_coef_order3}") # Log coefficients used

    # 使用传入的参数
    optimizer_G = torch.optim.AdamW(model.parameters(), lr=lr_G, weight_decay=weight_decay_G)
    
    # Conditionally initialize discriminator related objects
    if USE_DISCRIMINATOR:
        optimizer_D = torch.optim.AdamW(discriminator.parameters(), lr=lr_D, weight_decay=weight_decay_D)
        # total_steps 应该等于总批次数
        scheduler_D = torch.optim.lr_scheduler.OneCycleLR(
            optimizer_D, 
            max_lr=max_lr_D,
            total_steps=epochs * len(dataloader), # CORRECTED: Total number of batches
            pct_start=scheduler_pct_start,
            div_factor=scheduler_div_factor,
            final_div_factor=scheduler_final_div_factor
        )
        bce_loss = nn.BCELoss()
    else:
        optimizer_D, scheduler_D, bce_loss = None, None, None
    
    # total_steps 应该等于总批次数
    scheduler_G = torch.optim.lr_scheduler.OneCycleLR(
        optimizer_G, 
        max_lr=max_lr_G,
        total_steps=epochs * len(dataloader), # CORRECTED: Total number of batches
        pct_start=scheduler_pct_start,
        div_factor=scheduler_div_factor,
        final_div_factor=scheduler_final_div_factor
    )
    
    # 记录最佳损失值，用于早停 (基于验证损失)
    best_val_loss = float('inf') 
    patience_counter = 0
    # patience_limit 在函数参数中定义
    
    # 添加一次验证性前向传播，确保维度匹配
    print("执行验证性前向传播...")
    try:
        for condition, x_0, _ in dataloader:
            condition, x_0 = condition.to(device), x_0.to(device)
            batch_size = x_0.shape[0]
            t = torch.randint(0, model.T, (batch_size,), device=device)
            x_t, epsilon = model.add_noise(x_0, t)
            print(f"条件张量形状: {condition.shape}")
            print(f"噪声输入形状: {x_t.shape}")
            epsilon_pred = model(x_t, t, condition)
            print(f"预测输出形状: {epsilon_pred.shape}")
            print("验证成功，维度匹配！")
            break
    except Exception as e:
        print(f"验证失败: {e}")
        raise
    
    # --- 创建输出目录（如果不存在）---
    model_base_dir = "models"
    image_base_dir = "output_images"
    os.makedirs(model_base_dir, exist_ok=True)
    os.makedirs(image_base_dir, exist_ok=True)

    # --- 创建图片子目录 --- 
    img_subdirs = ["discriminator_evaluations", "stochasticity_comparisons", "smoothing_comparisons", "3d_plots", "specific_predictions"]
    for subdir in img_subdirs:
        os.makedirs(os.path.join(image_base_dir, subdir), exist_ok=True)
    # ------------------------------

    # 如果未指定过渡期，则默认为总 epochs 的一半
    if weight_transition_epochs is None:
        weight_transition_epochs = epochs // 2
    print(f"惩罚项权重将在前 {weight_transition_epochs} 个 epochs 内从初始值线性增长到目标值。")
    # Print individual weight transitions
    print(f"  日历权重: {initial_calendar_weight:.5f} -> {target_calendar_weight:.5f}")
    print(f"  垂直权重: {initial_vertical_weight:.5f} -> {target_vertical_weight:.5f}")
    print(f"  蝶式权重: {initial_butterfly_weight:.5f} -> {target_butterfly_weight:.5f}")
    print(f"  平滑权重: {initial_smooth_weight:.5f} -> {target_smooth_weight:.5f}")
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        total_loss = 0
        diffusion_loss_sum = 0
        arb_penalty_sum = 0
        smoothness_loss_sum = 0
        disc_loss_sum = 0
        gen_adv_loss_sum = 0
        # Add accumulators for individual penalties
        calendar_penalty_sum = 0
        vertical_penalty_sum = 0
        butterfly_penalty_sum = 0
        # Add accumulators for individual smoothness components
        lm1_sum, lm2_sum, lm3_sum = 0.0, 0.0, 0.0
        ltau1_sum, ltau2_sum, ltau3_sum = 0.0, 0.0, 0.0

        # --- NEW: Flag to ensure one-time logging ---
        weighted_loss_logged = False

        # --- 计算当前 epoch 的动态权重 (including independent arb weights) ---
        if epoch < weight_transition_epochs:
            progress = epoch / weight_transition_epochs
            # Keep original arb weight calculation for reference/comparison if needed
            # current_arb_weight = initial_arb_weight + (target_arb_weight - initial_arb_weight) * progress # Removed as it's aggregated
            current_smooth_weight = initial_smooth_weight + (target_smooth_weight - initial_smooth_weight) * progress
            # Calculate dynamic independent weights
            current_calendar_weight = initial_calendar_weight + (target_calendar_weight - initial_calendar_weight) * progress
            current_vertical_weight = initial_vertical_weight + (target_vertical_weight - initial_vertical_weight) * progress
            current_butterfly_weight = initial_butterfly_weight + (target_butterfly_weight - initial_butterfly_weight) * progress
        else:
            # current_arb_weight = target_arb_weight # Removed
            current_smooth_weight = target_smooth_weight
            # Use target independent weights
            current_calendar_weight = target_calendar_weight
            current_vertical_weight = target_vertical_weight
            current_butterfly_weight = target_butterfly_weight
        # ---------------------------------

        # 添加外层进度条显示epoch
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
        optimizer_G.zero_grad()  # 在epoch开始时清零梯度
        if USE_DISCRIMINATOR:
            optimizer_D.zero_grad()
        
        for i, (condition, x_0, _) in enumerate(pbar):
            # --- ROBUST FIX for UnboundLocalError ---
            if use_weighted_loss and not weighted_loss_logged:
                print(f"训练信息: 使用加权损失机制。阈值={extreme_return_threshold:.2%}, 极端权重={extreme_event_weight}x")
                weighted_loss_logged = True # Set flag to True after logging

            try:
                # 数据移动到设备
                condition, x_0 = condition.to(device), x_0.to(device)
                batch_size = x_0.shape[0]
                
                # ===== 训练生成器 =====
                # 添加噪声
                noise_time = time.time()
                t = torch.randint(0, model.T, (batch_size,), device=device)
                x_t, epsilon = model.add_noise(x_0, t)
                
                # 预测噪声
                pred_time = time.time()
                epsilon_pred = model(x_t, t, condition)
                
                # 计算扩散损失
                loss_time = time.time()
                if use_weighted_loss:
                    # 提取真实收益率
                    # x_0 shape: [batch, M, T, 2], channel 0 is R_t
                    log_returns = x_0[:, 0, 0, 0] # Shape [batch_size]
                    
                    # 创建权重张量
                    weights = torch.ones_like(log_returns)
                    weights[torch.abs(log_returns) > extreme_return_threshold] = extreme_event_weight
                    
                    # 计算每个样本的损失 (先在网格维度上平均)
                    per_sample_loss = ((epsilon_pred - epsilon) ** 2).mean(dim=(1, 2, 3))
                    
                    # 计算加权平均损失
                    diffusion_loss = (per_sample_loss * weights).mean()
                else:
                    diffusion_loss = F.mse_loss(epsilon_pred, epsilon)
                
                # 计算预测的 x_0
                alpha_bar_t = model.alpha_bar[t].view(-1, 1, 1, 1)
                x_0_hat = (x_t - torch.sqrt(1 - alpha_bar_t) * epsilon_pred) / torch.sqrt(alpha_bar_t)
                
                # 限制x_0_hat的范围
                x_0_hat = torch.clamp(x_0_hat, min=-10.0, max=10.0)
                
                R_hat = x_0_hat[:, :, :, 0]  # (batch, 11, 9)
                Δg_hat = x_0_hat[:, :, :, 1]
                g_t = condition[:, :, :, 0]
                
                # 限制Δg_hat的范围
                Δg_hat = torch.clamp(Δg_hat, min=-2.0, max=2.0)
                g_hat = g_t + Δg_hat
                
                # 限制g_hat的范围
                g_hat = torch.clamp(g_hat, min=-5.0, max=5.0)
                sigma_hat = torch.exp(g_hat)
                
                # 检查数值稳定性
                if torch.isnan(sigma_hat).any():
                    print(f"警告: sigma_hat 包含 NaN 值")
                    sigma_hat = torch.nan_to_num(sigma_hat, nan=0.0)
                
                # 惩罚项计算
                penalty_time = time.time()
                # Get individual arbitrage penalties
                r_t_batch = condition[:, 0, 0, 5]
                penalty_calendar, penalty_vertical, penalty_butterfly = model.compute_arbitrage_penalty_batch(sigma_hat, r_t_batch)
                # Calculate weighted arbitrage penalty sum
                arb_penalty_weighted = (current_calendar_weight * penalty_calendar +
                                      current_vertical_weight * penalty_vertical +
                                      current_butterfly_weight * penalty_butterfly)

                # Lm1, Lm2, Lm3, Lτ1, Lτ2, Lτ3 = model.compute_smoothness_penalty(g_hat[0]) # Get individual components
                # smoothness_loss = smooth_coef_order1 * (Lm1 + Lτ1) + smooth_coef_order2 * (Lm2 + Lτ2) + smooth_coef_order3 * (Lm3 + Lτ3) # Calculate weighted sum using passed coefs
                # smoothness_loss_sum += smoothness_loss.item()
                # # Accumulate individual smoothness components for logging
                # lm1_sum += Lm1.item(); lm2_sum += Lm2.item(); lm3_sum += Lm3.item()
                # ltau1_sum += Lτ1.item(); ltau2_sum += Lτ2.item(); ltau3_sum += Lτ3.item()

                # --- Updated Smoothness Calculation ---
                # Vectorized call on the whole batch g_hat [batch_size, M, T]
                Lm1, Lm2, Lm3, Lτ1, Lτ2, Lτ3 = model.compute_smoothness_penalty(g_hat)

                smoothness_loss = smooth_coef_order1 * (Lm1 + Lτ1) + \
                                  smooth_coef_order2 * (Lm2 + Lτ2) + \
                                  smooth_coef_order3 * (Lm3 + Lτ3)

                # Accumulate for logging
                smoothness_loss_sum += smoothness_loss.item()
                lm1_sum += Lm1.item(); lm2_sum += Lm2.item(); lm3_sum += Lm3.item()
                ltau1_sum += Lτ1.item(); ltau2_sum += Lτ2.item(); ltau3_sum += Lτ3.item()
                # ------------------------------------

                # 添加判别器对抗损失（仅当判别器已经训练且启用时）
                gen_adv_loss = 0.0 # Initialize as float
                if USE_DISCRIMINATOR and (epoch > 0 or i > len(dataloader) // 5):  
                    # 准备判别器输入: (g_hat, g_t)
                    # g_hat: [batch, M, T], g_t: [batch, M, T]
                    fake_input_gen = torch.cat([g_hat.unsqueeze(1), g_t.unsqueeze(1)], dim=1) # Shape: [batch, 2, M, T]
                    
                    # 使用判别器评估生成样本
                    fake_validity = discriminator(fake_input_gen) # Pass concatenated input

                    # 生成器希望判别器将生成样本判断为真实样本
                    real_labels = torch.ones_like(fake_validity, device=device)
                    gen_adv_loss = bce_loss(fake_validity, real_labels) * gan_loss_weight # 使用传入的权重
                
                # 总损失 (Use weighted arb penalty and updated smoothness)
                gen_loss = diffusion_loss + arb_penalty_weighted + current_smooth_weight * smoothness_loss + gen_adv_loss
                
                # 梯度累积
                gen_loss = gen_loss / gradient_accumulation_steps
                backprop_time = time.time()
                gen_loss.backward()
                
                # 检查梯度是否为 NaN
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any():
                            print(f"警告: {name} 的梯度包含 NaN 值")
                            param.grad = torch.nan_to_num(param.grad, nan=0.0)
                        # 限制梯度范围
                        torch.clamp_(param.grad, min=-1.0, max=1.0)
                
                # 每accumulation_steps步更新一次参数
                if (i + 1) % gradient_accumulation_steps == 0:
                    # 使用梯度裁剪防止梯度爆炸 - 使用传入的 clip_norm_G
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm_G)
                    optimizer_G.step()
                    optimizer_G.zero_grad()
                    scheduler_G.step() # 在每次优化器更新后步进
                
                # ===== 训练判别器 =====
                # 根据训练比例决定是否训练判别器
                train_disc = (random.random() < disc_train_ratio)
                disc_loss = torch.tensor(0.0, device=device) # Initialize disc_loss
                
                if USE_DISCRIMINATOR and train_disc:
                    try:
                        # --- 准备判别器输入 --- 
                        # 1. 真实样本 (g_hat_real, g_t)
                        # g_t is already [batch, M, T]
                        # Δg_real is x_0[:, :, :, 1] which is [batch, M, T]
                        g_hat_real = g_t + x_0[:, :, :, 1] # [batch, M, T]
                        real_input_disc = torch.cat([g_hat_real.unsqueeze(1), g_t.unsqueeze(1)], dim=1) # [batch, 2, M, T]
                        
                        # 2. 生成样本 (g_hat, g_t)
                        # g_hat is [batch, M, T]
                        fake_input_disc = torch.cat([g_hat.unsqueeze(1).detach(), g_t.unsqueeze(1).detach()], dim=1) # [batch, 2, M, T]
                        
                        # 3. 条件信息 (现在 g_t 已经包含在输入中，但 penalty 函数还需要单独的 g_t)
                        g_t_detached = g_t.detach()
                        
                        # 真假标签
                        real_labels = torch.ones(batch_size, 1, device=device)
                        fake_labels = torch.zeros(batch_size, 1, device=device)
                        
                        # 添加标签平滑
                        real_labels = real_labels * 0.9  # 真实标签平滑到0.9
                        fake_labels = fake_labels + 0.1  # 假标签平滑到0.1
                        
                        # 判别器评估真实样本
                        real_validity = discriminator(real_input_disc) # Pass concatenated input
                        real_loss = bce_loss(real_validity, real_labels)
                        
                        # 判别器评估生成样本
                        fake_validity = discriminator(fake_input_disc) # Pass concatenated input
                        fake_loss = bce_loss(fake_validity, fake_labels)
                        
                        # 添加梯度惩罚（WGAN-GP）
                        try:
                            # 传递 g_hat_real, g_hat.detach(), g_t_detached 给 penalty 函数
                            gp = discriminator.compute_gradient_penalty(g_hat_real.detach(), g_hat.detach(), g_t_detached) * gp_weight # 使用传入的梯度惩罚权重
                        except Exception as e:
                            print(f"梯度惩罚计算失败: {e}，改用零惩罚")
                            gp = torch.tensor(0.0, device=device)
                        
                        # 判别器总损失
                        disc_loss = (real_loss + fake_loss) / 2 + gp
                        
                        # 更新判别器
                        optimizer_D.zero_grad()
                        disc_loss.backward()
                        
                        # 判别器梯度裁剪 - 使用传入的 clip_norm_D
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=clip_norm_D)
                        optimizer_D.step()
                        scheduler_D.step() # 在每次优化器更新后步进
                        
                        # 累计判别器损失
                        disc_loss_sum += disc_loss.item()
                        # Accumulate individual penalties
                        calendar_penalty_sum += penalty_calendar.item()
                        vertical_penalty_sum += penalty_vertical.item()
                        butterfly_penalty_sum += penalty_butterfly.item()
                        # Accumulate individual smoothness components
                        lm1_sum += Lm1.item(); lm2_sum += Lm2.item(); lm3_sum += Lm3.item()
                        ltau1_sum += Lτ1.item(); ltau2_sum += Lτ2.item(); ltau3_sum += Lτ3.item()
                    except Exception as e:
                        print(f"判别器训练出错: {e}")
                        print(f"当前批次: {i}, epoch: {epoch}")
                        if 'Δg_hat' in locals():
                            print(f"Δg_hat形状: {Δg_hat.shape}")
                        # disc_loss is already initialized to 0 tensor
                
                # 累计损失
                total_loss += gen_loss.item() * gradient_accumulation_steps
                diffusion_loss_sum += diffusion_loss.item()
                # arb_penalty_sum is no longer directly computed, sum the individuals if needed
                # arb_penalty_sum += arb_penalty_weighted.item() # This includes weights
                smoothness_loss_sum += smoothness_loss.item() # Accumulate the calculated total smoothness loss
                gen_adv_loss_sum += gen_adv_loss.item() if isinstance(gen_adv_loss, torch.Tensor) else gen_adv_loss
                
                # 计算各步骤耗时
                end_time = time.time()
                times = {
                    'noise': f'{pred_time-noise_time:.3f}秒',
                    'pred': f'{loss_time-pred_time:.3f}秒',
                    'penalty': f'{backprop_time-penalty_time:.3f}秒',
                    'backprop': f'{end_time-backprop_time:.3f}秒',
                    'total': f'{end_time-noise_time:.3f}秒'
                }
                
                # 释放不需要的张量，减少内存使用
                del condition, x_0, x_t, epsilon, epsilon_pred, alpha_bar_t, x_0_hat
                del R_hat, Δg_hat, g_t, g_hat, sigma_hat
                # if i % 5 == 0:
                #     torch.cuda.empty_cache()
                
                # 更新进度条显示当前loss和耗时
                if i % 5 == 0:  # 每5个batch更新一次详细信息
                    log_postfix = {
                        'loss': f'{gen_loss.item():.4f}',
                        'diff_loss': f'{diffusion_loss.item():.4f}',
                        # 'arb_loss': f'{arb_penalty.item():.4f}', # Old aggregated value
                        'cal_pen': f'{penalty_calendar.item():.4f}', # Calendar penalty
                        'ver_pen': f'{penalty_vertical.item():.4f}', # Vertical penalty
                        'fly_pen': f'{penalty_butterfly.item():.4f}', # Butterfly penalty
                        'smooth_loss': f'{smoothness_loss.item():.4f}',
                        'adv_loss': f'{gen_adv_loss.item() if isinstance(gen_adv_loss, torch.Tensor) else gen_adv_loss:.4f}',
                        # 'disc_loss': f'{disc_loss.item() if train_disc else 0:.4f}', # Replaced below
                        'lr_G': f'{optimizer_G.param_groups[0]["lr"]:.2e}',
                        't_avg': f'{t.float().mean().item():.1f}', # <<< 新增：记录平均时间步
                        'batch_time': times['total']
                    }
                    if USE_DISCRIMINATOR:
                        log_postfix['disc_loss'] = f'{disc_loss.item():.4f}' # Add disc_loss only if used
                        log_postfix['lr_D'] = f'{optimizer_D.param_groups[0]["lr"]:.2e}' # Add lr_D only if used
                    pbar.set_postfix(log_postfix)
                else:
                    pbar.set_postfix({'loss': f'{gen_loss.item():.4f}'})
            except Exception as e:
                print(f"\n批次 {i} 处理失败: {e}")
                print(f"条件张量: {condition.shape}")
                print(f"输入张量: {x_0.shape}")
                if 'x_t' in locals():
                    print(f"噪声张量: {x_t.shape}")
                if 'epsilon_pred' in locals():
                    print(f"预测张量: {epsilon_pred.shape}")
                raise
        
        # 计算平均损失
        avg_loss = total_loss / len(dataloader)
        avg_diffusion_loss = diffusion_loss_sum / len(dataloader)
        # Calculate average individual penalties
        avg_calendar_penalty = calendar_penalty_sum / len(dataloader)
        avg_vertical_penalty = vertical_penalty_sum / len(dataloader)
        avg_butterfly_penalty = butterfly_penalty_sum / len(dataloader)
        # avg_arb_penalty = arb_penalty_sum / len(dataloader) # Old aggregated value
        avg_smoothness_loss = smoothness_loss_sum / len(dataloader)
        avg_gen_adv_loss = gen_adv_loss_sum / len(dataloader)
        avg_disc_loss = disc_loss_sum / max(1, int(len(dataloader) * disc_train_ratio)) if USE_DISCRIMINATOR else 0.0
        # Calculate average smoothness components
        avg_lm1 = lm1_sum / len(dataloader)
        avg_lm2 = lm2_sum / len(dataloader)
        avg_lm3 = lm3_sum / len(dataloader)
        avg_ltau1 = ltau1_sum / len(dataloader)
        avg_ltau2 = ltau2_sum / len(dataloader)
        avg_ltau3 = ltau3_sum / len(dataloader)
        
        # 检查平均损失是否为 NaN
        # Add checks for individual penalties and smoothness components (optional, might be too verbose)
        if np.isnan(avg_loss) or np.isnan(avg_diffusion_loss) or np.isnan(avg_calendar_penalty) or np.isnan(avg_vertical_penalty) or np.isnan(avg_butterfly_penalty) or np.isnan(avg_smoothness_loss):
            print(f"警告: 平均损失包含 NaN 值")
            print(f"avg_loss: {avg_loss}")
            print(f"avg_diffusion_loss: {avg_diffusion_loss}")
            # print(f"avg_arb_penalty: {avg_arb_penalty}")
            print(f"avg_calendar_penalty: {avg_calendar_penalty}")
            print(f"avg_vertical_penalty: {avg_vertical_penalty}")
            print(f"avg_butterfly_penalty: {avg_butterfly_penalty}")
            print(f"avg_smoothness_loss: {avg_smoothness_loss}")
            continue
        
        # 打印详细的epoch统计信息
        epoch_time = time.time() - epoch_start_time
        print(f"\nEpoch {epoch+1}/{epochs} 完成, 耗时: {epoch_time:.2f}秒")
        # Update print statement to show individual penalties
        print(f"生成器平均损失: {avg_loss:.4f} (扩散损失: {avg_diffusion_loss:.4f}, \n"
              f"  套利惩罚 (日历: {avg_calendar_penalty:.4f}, 垂直: {avg_vertical_penalty:.4f}, 蝶式: {avg_butterfly_penalty:.4f}), \n"
              f"  平滑惩罚 (加权后): {avg_smoothness_loss * current_smooth_weight:.4f}, 对抗损失: {avg_gen_adv_loss:.4f})") # <-- Updated smoothness display
        # Add print for individual smoothness components
        print(f"  平滑分量 (Avg): Lm1={avg_lm1:.4f}, Lm2={avg_lm2:.4f}, Lm3={avg_lm3:.4f} | Lτ1={avg_ltau1:.4f}, Lτ2={avg_ltau2:.4f}, Lτ3={avg_ltau3:.4f}") # Added smoothness components
        if USE_DISCRIMINATOR:
            print(f"判别器平均损失: {avg_disc_loss:.4f}")
            print(f"学习率: G={optimizer_G.param_groups[0]['lr']:.2e}, D={optimizer_D.param_groups[0]['lr']:.2e}")
        else:
            print(f"学习率: G={optimizer_G.param_groups[0]['lr']:.2e}")
        print(f"当前惩罚权重: 日历={current_calendar_weight:.5f}, 垂直={current_vertical_weight:.5f}, 蝶式={current_butterfly_weight:.5f}, 平滑={current_smooth_weight:.5f}") # 打印当前权重, added smooth
        
        # --- 验证步骤 ---
        model.eval()  # 设置模型为评估模式
        total_val_diffusion_loss = 0
        total_val_arb_penalty = 0 # <<< 新增：累加验证集套利惩罚
        total_val_combined_loss = 0 # <<< 新增：累加组合验证损失
        # val_arb_penalty_scale = 1.0 # <-- 新增: 验证套利惩罚缩放因子
        
        with torch.no_grad():
            val_pbar = tqdm(val_dataloader, desc=f'Epoch {epoch+1} Validation', leave=False)
            for condition_val, x_0_val, _ in val_pbar:
                condition_val, x_0_val = condition_val.to(device), x_0_val.to(device)
                batch_size_val = x_0_val.shape[0]
                t_val = torch.randint(0, model.T, (batch_size_val,), device=device)
                x_t_val, epsilon_val = model.add_noise(x_0_val, t_val)
                epsilon_pred_val = model(x_t_val, t_val, condition_val)
                val_diffusion_loss_batch = F.mse_loss(epsilon_pred_val, epsilon_val)
                total_val_diffusion_loss += val_diffusion_loss_batch.item()
                
                # --- 新增: 计算验证套利惩罚 ---
                alpha_bar_t_val = model.alpha_bar[t_val].view(-1, 1, 1, 1)
                x_0_hat_val = (x_t_val - torch.sqrt(1 - alpha_bar_t_val) * epsilon_pred_val) / torch.sqrt(alpha_bar_t_val)
                x_0_hat_val = torch.clamp(x_0_hat_val, min=-10.0, max=10.0)
                
                Δg_hat_val = x_0_hat_val[:, :, :, 1]
                g_t_val = condition_val[:, :, :, 0]
                g_hat_val = g_t_val + torch.clamp(Δg_hat_val, min=-2.0, max=2.0)
                g_hat_val = torch.clamp(g_hat_val, min=-5.0, max=5.0)
                sigma_hat_val = torch.exp(g_hat_val)
                sigma_hat_val = torch.nan_to_num(sigma_hat_val, nan=0.0) # 检查 NaN

                r_t_batch_val = condition_val[:, 0, 0, 5]
                penalty_calendar_val, penalty_vertical_val, penalty_butterfly_val = model.compute_arbitrage_penalty_batch(sigma_hat_val, r_t_batch_val)
                arb_penalty_weighted_val = (target_calendar_weight * penalty_calendar_val +
                                            target_vertical_weight * penalty_vertical_val +
                                            target_butterfly_weight * penalty_butterfly_val)
                
                # 计算组合损失，对套利惩罚进行缩放
                val_combined_loss_batch = val_diffusion_loss_batch + arb_penalty_weighted_val * val_arb_penalty_scale
                total_val_combined_loss += val_combined_loss_batch.item()
                # -----------------------------
                
                # 清理显存
                del condition_val, x_0_val, x_t_val, epsilon_val, epsilon_pred_val
                del x_0_hat_val, Δg_hat_val, g_t_val, g_hat_val, sigma_hat_val # 清理新变量
                torch.cuda.empty_cache()
        
        avg_val_diffusion_loss = total_val_diffusion_loss / len(val_dataloader)
        avg_val_arb_penalty = total_val_arb_penalty / len(val_dataloader) # <<< 新增：计算平均验证集套利惩罚
        avg_val_combined_loss = total_val_combined_loss / len(val_dataloader) # <-- 新增: 计算平均组合损失
        print(f"验证扩散损失 (MSE): {avg_val_diffusion_loss:.6f}, 组合验证损失: {avg_val_combined_loss:.6f}") # <-- 更新日志
        model.train() # 恢复训练模式
        # ---------
        
        # 早停策略 (基于组合验证损失) <-- 更新
        if avg_val_combined_loss < best_val_loss:
            best_val_loss = avg_val_combined_loss
            patience_counter = 0
            # 保存最佳模型 (基于组合验证性能) <-- 更新描述
            print(f"发现更好的模型 (组合验证损失: {best_val_loss:.6f})，保存中...")
            save_dict = {
                'generator': model.state_dict(),
                'epoch': epoch,
                'best_val_loss': best_val_loss # 保存的是组合损失
            }
            if USE_DISCRIMINATOR:
                 save_dict['discriminator'] = discriminator.state_dict()
            torch.save(save_dict, best_model_save_path) # 使用传入的路径
        else:
            patience_counter += 1
            print(f"组合验证损失未改善 ({patience_counter}/{patience_limit})") # <-- 更新日志
            
        if patience_counter >= patience_limit:
            print(f"早停触发: {patience_limit} 个 epoch 组合验证损失未改善。最佳组合验证损失: {best_val_loss:.6f}") # <-- 更新日志
            break
            
        # 定期保存模型 (检查点)
        if (epoch + 1) % save_interval == 0:
            # 使用传入的检查点目录和前缀
            checkpoint_path = f"{checkpoint_save_prefix}{epoch+1}.pth" 
            save_dict_checkpoint = {
                'generator': model.state_dict(),
                'epoch': epoch,
                'generator_optimizer': optimizer_G.state_dict(),
                'generator_scheduler': scheduler_G.state_dict(),
                'current_val_loss': avg_val_combined_loss # 保存当前组合验证损失 <-- 更新
            }
            if USE_DISCRIMINATOR:
                save_dict_checkpoint['discriminator'] = discriminator.state_dict()
                save_dict_checkpoint['discriminator_optimizer'] = optimizer_D.state_dict()
                save_dict_checkpoint['discriminator_scheduler'] = scheduler_D.state_dict()
            torch.save(save_dict_checkpoint, checkpoint_path)
            print(f"模型检查点已保存至: {checkpoint_path}")
    
    total_time = time.time() - total_start_time
    print(f"\n训练完成! 总耗时: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
    
    # 加载此种子训练得到的最佳模型
    if os.path.exists(best_model_save_path):
        print(f"加载最佳模型: {best_model_save_path}...")
        checkpoint = torch.load(best_model_save_path)
        model.load_state_dict(checkpoint['generator'])
        if USE_DISCRIMINATOR and 'discriminator' in checkpoint:
            # discriminator.load_state_dict(checkpoint['discriminator']) # Commented out to avoid loading potentially incompatible weights
            print(f"已找到判别器权重，但已注释掉加载，避免不兼容问题。")
        elif USE_DISCRIMINATOR:
             print(f"警告：启用了判别器，但未在最佳模型检查点 {best_model_save_path} 中找到其状态字典。")
        elif not USE_DISCRIMINATOR and 'discriminator' in checkpoint:
             print(f"警告：禁用了判别器，但在最佳模型检查点 {best_model_save_path} 中找到了其状态字典（将被忽略）。")
    else:
        print(f"警告：未找到最佳模型文件 {best_model_save_path}，将使用训练结束时的模型状态。")
    
    # Return the models and the coefficients used (these were passed in)
    return model, discriminator # No need to return coefs, they were input

# 添加可视化函数
def visualize_specific_predictions(test_dataset, model, device, 
                               tau_values=[1/252, 1/52, 1/12, 1/4], 
                               m_values=[0.8, 1, 1.2], 
                               output_base_dir="output_images", 
                               seed=None, 
                               vis_params=None): # <<< Added vis_params
    """
    对特定tau和moneyness值生成波动率预测的时间序列可视化图
    
    Parameters:
    -----------
    test_dataset: 测试数据集
    model: 训练好的扩散模型
    device: 计算设备
    tau_values: 要分析的到期时间值列表
    m_values: 要分析的moneyness值列表
    output_base_dir: 图片保存的根目录
    seed: 当前的随机种子
    vis_params: (dict, optional) 包含可视化特定参数的字典
    """
    print("生成特定tau和moneyness值的波动率预测图...")
    
    # Initialize vis_params if None
    if vis_params is None:
        vis_params = {}
    
    # Get parameters from vis_params or use defaults
    num_samples_ci = vis_params.get('num_samples_ci', 1) # Default to 1 if not provided
    eta_for_ci = vis_params.get('eta_for_ci', 0.0)       # Default to 0.0 if not provided
    num_steps_vis = vis_params.get('num_steps_vis', 50) # Default sampling steps for vis (was 200)
    ci_level = vis_params.get('confidence_level', 0.95) # Confidence level for interval
    vis_batch_size = vis_params.get('batch_size', 32) # Batch size for visualization
    tau_name_map = vis_params.get('tau_name_map', {1/252: "1D", 1/52: "1W", 1/12: "1M", 1/4: "3M"}) # Default name mapping
    
    # 创建特定于种子的结果目录
    if seed is None:
        result_dir = os.path.join(output_base_dir, "specific_predictions", "seed_unknown")
    else:
        result_dir = os.path.join(output_base_dir, "specific_predictions", f"seed_{seed}")
    os.makedirs(result_dir, exist_ok=True)
    
    # 找到对应的tau和m索引
    tau_indices = [np.abs(tau_grid - tau).argmin() for tau in tau_values]
    m_indices = [np.abs(m_grid - m).argmin() for m in m_values]
    
    print(f"选择的tau值: {tau_values}, 对应索引: {tau_indices}")
    print(f"选择的m值: {m_values}, 对应索引: {m_indices}")
    
    # 确保模型处于评估模式
    model.eval()
    
    # 收集预测和实际数据
    pred_data = {}    # 格式: {(m,tau): [(date, predicted_value, lower_bound, upper_bound), ...]}
    actual_data = {}  # 格式: {(m,tau): [(date, actual_value), ...]}
    
    # 初始化数据结构
    for m in m_values:
        for tau in tau_values:
            pred_data[(m, tau)] = []
            actual_data[(m, tau)] = []
    
    # 使用 DataLoader 进行批量处理以提高效率
    vis_dataloader = DataLoader(test_dataset, batch_size=vis_batch_size, shuffle=False)
    print(f"处理测试集样本进行可视化，批大小: {vis_batch_size}, 有效样本数: {len(test_dataset)}")
    
    # Calculate z-score for confidence interval
    alpha = 1 - ci_level
    z_score = norm.ppf(1 - alpha / 2) if num_samples_ci > 1 else 0 # Calculate z-score only if needed
    
    # 对每个批次进行预测
    for condition_batch, real_x_0_batch, idx_batch in tqdm(vis_dataloader, desc="生成预测可视化"):
        condition_batch = condition_batch.to(device)
        
        # Generate samples (potentially multiple for CI) in batches
        with torch.no_grad():
            batch_samples = []
            for _ in range(num_samples_ci):
                pred_batch = model.sample(condition_batch, device, num_steps=num_steps_vis, eta=eta_for_ci)
                batch_samples.append(pred_batch)
            
            # Calculate mean and std for CI across the batch
            samples_stacked = torch.stack(batch_samples, dim=0)  # [num_samples_ci, B, M, T, 2]
            samples_mean = samples_stacked.mean(dim=0)  # [B, M, T, 2]
            
            if num_samples_ci > 1:
                samples_std = samples_stacked.std(dim=0)    # [B, M, T, 2]
                lower_bound = samples_mean - z_score * samples_std  # [B, M, T, 2]
                upper_bound = samples_mean + z_score * samples_std  # [B, M, T, 2]
            else: # If only one sample, no CI
                lower_bound = samples_mean
                upper_bound = samples_mean

        # --- 解包批处理结果并存储 ---
        for i in range(condition_batch.shape[0]):
            idx = idx_batch[i].item()
            real_x_0 = real_x_0_batch[i]
            
            # 为每个观察点存储预测和实际值
            for m_idx, m in zip(m_indices, m_values):
                for tau_idx, tau in zip(tau_indices, tau_values):
                    # 提取预测的log波动率变化和置信区间 (从批次中)
                    g_t = condition_batch[i, m_idx, tau_idx, 0].cpu().item()
                    delta_g_pred = samples_mean[i, m_idx, tau_idx, 1].cpu().item()
                    delta_g_lower = lower_bound[i, m_idx, tau_idx, 1].cpu().item()
                    delta_g_upper = upper_bound[i, m_idx, tau_idx, 1].cpu().item()
                    
                    # 转换为波动率
                    vol_pred = np.exp(g_t + delta_g_pred)
                    vol_lower = np.exp(g_t + delta_g_lower)
                    vol_upper = np.exp(g_t + delta_g_upper)
                    
                    # 提取实际的log波动率变化
                    delta_g_actual = real_x_0[m_idx, tau_idx, 1].cpu().item()
                    vol_actual = np.exp(g_t + delta_g_actual)
                    
                    # 获取当前日期 (使用修正后的索引逻辑)
                    t_idx = idx + 2
                    if hasattr(test_dataset, 'dates') and test_dataset.dates is not None and t_idx < len(test_dataset.dates):
                        current_date = test_dataset.dates[t_idx] # 修正日期索引
                    else:
                        current_date = idx # 回退到使用索引
                    
                    # 存储数据
                    pred_data[(m, tau)].append((current_date, vol_pred, vol_lower, vol_upper))
                    actual_data[(m, tau)].append((current_date, vol_actual))
    
    # 创建可视化图表
    for m in m_values:
        for tau in tau_values:
            tau_name = tau_name_map.get(tau, f"{tau:.4f}") # Use name map
            
            plt.figure(figsize=(12, 6))
            
            # 提取数据
            dates = [item[0] for item in pred_data[(m, tau)]]
            lower_bounds = [item[2] for item in pred_data[(m, tau)]]
            upper_bounds = [item[3] for item in pred_data[(m, tau)]]
            
            actual_dates = [item[0] for item in actual_data[(m, tau)]]
            actual_values = [item[1] for item in actual_data[(m, tau)]]
            
            # 绘制实际值
            plt.plot(actual_dates, actual_values, 'r-', label='Actual')
            
            # 绘制置信区间 (only if num_samples_ci > 1)
            if num_samples_ci > 1:
                # 使用 fill_between 绘制置信区间，不再绘制均值线
                plt.fill_between(dates, lower_bounds, upper_bounds, color='blue', alpha=0.2, label=f'Generated {int(ci_level*100)}% CI')
            else:
                # If no CI, plot the single prediction line
                pred_values = [item[1] for item in pred_data[(m, tau)]]
                plt.plot(dates, pred_values, 'b-', label='Prediction')

            # 设置图表属性
            plt.title(f'Volatility Prediction (m={m}, tau={tau_name})') # Updated title
            plt.xlabel('Date')
            plt.ylabel('Volatility')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            # 设置适当的日期格式
            try:
                if dates and isinstance(dates[0], (pd.Timestamp, np.datetime64)):
                    plt.gcf().autofmt_xdate()
            except Exception as e_fmt:
                print(f"日期格式设置失败: {e_fmt}")
                
            plt.tight_layout()
            
            # 保存图表
            safe_tau_name = tau_name.replace('/','-') # Make tau name filename-safe
            save_path = os.path.join(result_dir, f'vol_pred_m{m:.2f}_tau{safe_tau_name}.png')
            try:
                plt.savefig(save_path, dpi=300)
                plt.close()
            except Exception as e_save:
                 print(f"保存图像 {save_path} 失败: {e_save}")
                 plt.close()
            
            # print(f"已保存: {save_path}") # Reduce print frequency
    
    print(f"预测可视化已保存至 {result_dir} 目录")

# 新增函数：评估判别器在真实数据上的表现
def evaluate_discriminator_on_real_data(discriminator, train_dataset, test_dataset, device, output_filename="discriminator_real_data_evaluation.png"):
    """
    使用训练好的判别器评估真实数据（训练集和测试集），
    并绘制分数随时间变化的散点图。
    """
    print(f"\n使用判别器评估真实数据...")
    discriminator.eval()  # 确保判别器处于评估模式
    train_scores, train_dates = [], []
    test_scores, test_dates = [], []

    # 检查数据集是否包含日期信息
    has_train_dates = hasattr(train_dataset, 'dates') and train_dataset.dates is not None
    has_test_dates = hasattr(test_dataset, 'dates') and test_dataset.dates is not None

    with torch.no_grad():
        # 处理训练数据
        if has_train_dates:
            print("处理训练集数据...")
            # 确保日期列表长度足够
            num_train_samples = min(len(train_dataset), len(train_dataset.dates))
            if num_train_samples < len(train_dataset):
                print(f"警告：训练集日期信息不足，仅处理前 {num_train_samples} 个样本。")
            
            for idx in tqdm(range(num_train_samples), desc="评估训练集"):
                condition, x_0 = train_dataset[idx]
                # ✅ 修复：条件和目标来自同一时刻，使用相同的日期索引
                date = train_dataset.dates[idx] # condition和x_0对应同一时刻

                condition = condition.unsqueeze(0).to(device)
                x_0 = x_0.unsqueeze(0).to(device)
                
                # 提取真实的 Δg_t (判别器期望的第一个参数)
                real_delta_g = x_0[:, :, :, 1].unsqueeze(1) # Shape [1, 1, M, T]
                
                # # 不再需要 Permute condition
                # condition_permuted = condition.permute(0, 3, 1, 2) # Shape [1, 4, M, T]

                # --- 准备新的判别器输入 (g_hat_real, g_t) ---
                g_t = condition[:, :, :, 0] # [1, M, T]
                g_hat_real = g_t + real_delta_g.squeeze(1) # [1, M, T]
                disc_input_real = torch.cat([g_hat_real.unsqueeze(1), g_t.unsqueeze(1)], dim=1) # [1, 2, M, T]
                
                # 获取判别器分数
                score = discriminator(disc_input_real).item() # Pass concatenated input
                train_scores.append(score)
                train_dates.append(date)
        else:
            print("警告：训练数据集缺少日期信息，跳过评估。")

        # 处理测试数据
        if has_test_dates:
            print("处理测试集数据...")
            num_test_samples = min(len(test_dataset), len(test_dataset.dates))
            if num_test_samples < len(test_dataset):
                 print(f"警告：测试集日期信息不足，仅处理前 {num_test_samples} 个样本。")

            for idx in tqdm(range(num_test_samples), desc="评估测试集"):
                condition, x_0 = test_dataset[idx]
                # ✅ 修复：条件和目标来自同一时刻，使用相同的日期索引
                date = test_dataset.dates[idx] # condition和x_0对应同一时刻

                condition = condition.unsqueeze(0).to(device)
                x_0 = x_0.unsqueeze(0).to(device)
                
                # 提取真实的 Δg_t 
                real_delta_g = x_0[:, :, :, 1].unsqueeze(1) # Shape [1, 1, M, T]
                
                # --- 准备新的判别器输入 (g_hat_real, g_t) ---
                g_t = condition[:, :, :, 0] # [1, M, T]
                g_hat_real = g_t + real_delta_g.squeeze(1) # [1, M, T]
                disc_input_real = torch.cat([g_hat_real.unsqueeze(1), g_t.unsqueeze(1)], dim=1) # [1, 2, M, T]

                # 获取判别器分数
                score = discriminator(disc_input_real).item() # Pass concatenated input

                test_scores.append(score)
                test_dates.append(date)
        else:
             print("警告：测试数据集缺少日期信息，跳过评估。")

    # --- 绘图 --- 
    if not train_dates and not test_dates:
        print("未找到带有日期的有效数据进行绘图。")
        return

    print("绘制判别器分数图...")
    fig, ax = plt.subplots(figsize=(14, 7))

    # 绘制训练集分数
    if train_dates:
        # 转换日期格式以兼容 matplotlib
        plot_train_dates = pd.to_datetime(train_dates)
        ax.scatter(plot_train_dates, train_scores, label="Training data", s=5, color='purple', alpha=0.7)

    # 绘制测试集分数
    if test_dates:
        plot_test_dates = pd.to_datetime(test_dates)
        ax.scatter(plot_test_dates, test_scores, label="Testing data", s=5, color='blue', alpha=0.7)

    ax.set_xlabel("Date")
    ax.set_ylabel("Score")
    ax.set_title("Trained discriminator evaluated on the real data")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    
    # 优化日期显示
    fig.autofmt_xdate()
    
    # 设置 Y 轴范围 (可选, 根据需要调整)
    ax.set_ylim(bottom=0, top=1.05) 

    plt.tight_layout()
    try:
        plt.savefig(output_filename, dpi=300)
        print(f"判别器评估图已保存至: {output_filename}")
    except Exception as e:
        print(f"保存图像失败: {e}")
    plt.close(fig)

# --- 主程序 ---
if __name__ == "__main__":
    torch.multiprocessing.set_start_method('spawn', force=True)  # 启用多进程支持

    print("=" * 50)
    print("Volatility Surface Diffusion Model Training - Multiple Seeds")
    print("=" * 50)

    # --- 定义全局路径 ---
    model_base_dir = "models"
    image_base_dir = "output_images"
    os.makedirs(model_base_dir, exist_ok=True)
    os.makedirs(image_base_dir, exist_ok=True)

    # --- 创建图片子目录 --- 
    img_subdirs = ["discriminator_evaluations", "stochasticity_comparisons", "smoothing_comparisons", "3d_plots", "specific_predictions"]
    for subdir in img_subdirs:
        os.makedirs(os.path.join(image_base_dir, subdir), exist_ok=True)
    # --------------------

    # 定义要测试的种子数量和范围
    num_random_seeds = 10
    min_seed_value = 1
    max_seed_value = 1000 # 您可以根据需要调整最大值

    # 生成指定数量的随机正整数种子 (无重复)
    print(f"正在生成 {num_random_seeds} 个范围在 [{min_seed_value}, {max_seed_value}] 的随机种子...")
    if max_seed_value - min_seed_value + 1 < num_random_seeds:
        print(f"警告：种子范围 ({min_seed_value}-{max_seed_value}) 小于所需的种子数量 ({num_random_seeds})。将使用范围内所有可能的种子。")
        seeds_to_test = list(range(min_seed_value, max_seed_value + 1))
    else:
        seeds_to_test = random.sample(range(min_seed_value, max_seed_value + 1), num_random_seeds)
    seeds_to_test = [42]
    # 将种子列表转换为字符串
    seeds_to_test_str = ', '.join(map(str, seeds_to_test))
    print(f"将要测试的 {len(seeds_to_test)} 个随机种子: {seeds_to_test_str}")

    # 初始化用于跟踪最佳种子的变量
    best_seed = None
    lowest_avg_mse = float('inf')

    for seed in seeds_to_test:
        print(f"\n{'='*20} 开始处理种子: {seed} {'='*20}")

        # 控制随机性
        print(f"设置随机种子为: {seed}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # 检查设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        pin_memory_flag = (device.type == 'cuda') # <-- 确定 pin_memory 是否启用

        # 配置参数 - 集中到 config字典
        config = {
            # Basic Info & Switches
            'seed': seed,
            'USE_DISCRIMINATOR': True,
            'FORCE_RETRAIN': True , # 保持 False，除非需要强制重训
            'device': device,
            'pin_memory': pin_memory_flag,
            # Data & Sampling
            'csv_path': "final_spx_options_data.csv", # <--- 使用这个最终文件
            'use_smoothing_dataset': True,
            'split_date': "2020-01-01",
            'ddim_eta_default': 0.3,
            'ddim_steps_eval': 500, # Default num_steps for eval
            # Training Hyperparameters
            'epochs': 300,
            'batch_size': 64,
            'num_workers': 4, # 保持为 0，根据之前日志
            'save_interval': 5, # 保存间隔
            'lr_G': 5e-05,
            'max_lr_G': 0.0003722418246770085,
            'weight_decay_G': 1e-4,
            'lr_D': 2e-5,
            'max_lr_D': 2e-4,
            'weight_decay_D': 1e-4,
            'scheduler_pct_start': 0.2,
            'scheduler_div_factor': 10.0,
            'scheduler_final_div_factor': 10.0,
            'gradient_accumulation_steps': 2,
            'clip_norm_G': 0.5,
            'clip_norm_D': 1.0,
            'disc_train_ratio': 0.8,
            'patience_limit': 75,
            # Loss Weights
            'initial_calendar_weight': 0.0001, 'target_calendar_weight': 0.05,
            'initial_vertical_weight': 0.0001, 'target_vertical_weight': 0.05,
            'initial_butterfly_weight': 0.0001, 'target_butterfly_weight': 0.055,
            'initial_smooth_weight': 0.00001, 'target_smooth_weight': 0.0008618, # Kept moderate smoothness
            'weight_transition_epochs': None, # 设置为 None，稍后计算
            'gan_loss_weight': 0.355,
            'gp_weight': 10.0,
            'val_arb_penalty_scale': 1, 
            # --- NEW: Add Weighted Loss Params to config ---
            'use_weighted_loss': True,
            'extreme_return_threshold': 0.03,
            'extreme_event_weight': 5.0,
            # ---------------------------------------------
            # --- Add Smoothness Coefficients to config ---
            'smooth_coef_order1': 1.0,
            'smooth_coef_order2': 2.45,
            'smooth_coef_order3': 1.0,
            # ---------------------------------------------
            # --- Visualization Parameters ---
            'visualization_params': {
                'num_samples_ci': 20,
                'confidence_level': 0.95,
                'eta_for_ci': 0.3,
                'num_steps_vis': 50,
                'batch_size': 32, # 添加可视化批处理大小
            }
        }
        config['weight_transition_epochs'] = config['epochs'] *2// 3 # 计算过渡期

        # 使用 config 中的值
        print(f"配置：是否使用判别器 = {config['USE_DISCRIMINATOR']}")
        print(f"配置：是否强制重新训练 = {config['FORCE_RETRAIN']}")

        # --- 加载训练集 --- 
        print(f"[Seed {seed} - Step 1.1] Loading Training Data")
        print(f"Using volatility surface smoothing: {'Yes' if config['use_smoothing_dataset'] else 'No'}")
        print(f"数据集划分日期: {config['split_date']}，之前为训练集，之后为测试集")
        train_dataset = VolatilityDataset(
            config['csv_path'], # 使用修正后的键名
            device=config['device'],
            use_smoothing=config['use_smoothing_dataset'],
            split='train',
            split_date=config['split_date'],
            seed=config['seed']
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config['num_workers'],
            pin_memory=config['pin_memory'],
            persistent_workers=(config['num_workers'] > 0)
        )
        print(f"训练数据加载器已创建，batch_size={config['batch_size']}, num_workers={config['num_workers']}, pin_memory={config['pin_memory']}, persistent_workers={(config['num_workers'] > 0)}, 共{len(train_dataloader)}批次")
 
        # --- 加载测试集 --- 
        print(f"[Seed {seed} - Step 1.2] Loading Test Data")
        test_dataset = VolatilityDataset(
            config['csv_path'], # 使用修正后的键名
            device=config['device'],
            use_smoothing=config['use_smoothing_dataset'],
            split='test',
            split_date=config['split_date'],
            seed=config['seed']
        )
        print(f"测试集数据加载完成，样本数量: {len(test_dataset)}")

        # --- 创建测试数据加载器 (用于验证) ---
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=config['num_workers'],
            pin_memory=config['pin_memory'],
            persistent_workers=(config['num_workers'] > 0)
        )
        print(f"测试/验证数据加载器已创建，共{len(test_dataloader)}批次")
        # ---------

        # 数据验证
        print(f"[Seed {seed} - Step 1.3] Data Validation")
        try:
            print("验证训练集第一个样本...")
            condition, x_0, idx = train_dataset[0]
            print(f"条件张量形状: {condition.shape}, 类型: {condition.dtype}")
            print(f"目标张量形状: {x_0.shape}, 类型: {x_0.dtype}")
            print(f"样本索引: {idx}")

            # 测试批处理
            print("\n验证训练集批处理...")
            for batch_idx, (batch_condition, batch_x_0, batch_idx_tensor) in enumerate(train_dataloader):
                print(f"批次 {batch_idx}: 条件形状 {batch_condition.shape}, 目标形状 {batch_x_0.shape}, 索引形状 {batch_idx_tensor.shape}")
                break  # 只测试第一个批次

            print("数据验证成功!")
        except Exception as e:
            print(f"数据验证失败: {e}")
            raise

        # 初始化模型
        print(f"\n[Seed {seed} - Step 2] Model Initialization")
        # 使用超参数 T, beta_start, beta_end
        model = DiffusionModel(device, T=2000, beta_start=1e-5, beta_end=0.01).to(device)

        # 初始化判别器 (conditionally)
        discriminator = None
        if config['USE_DISCRIMINATOR']:
            print("Initializing discriminator model")
            discriminator = VolatilityDiscriminator(input_channels=2).to(device) # Reverted to 2 channels
        else:
            print("Skipping discriminator initialization.")

        total_params_G = sum(p.numel() for p in model.parameters())
        print(f"Generator parameters: {total_params_G:,}")
        if config['USE_DISCRIMINATOR']:
            total_params_D = sum(p.numel() for p in discriminator.parameters())
            print(f"Discriminator parameters: {total_params_D:,}")

        # 测试模型前向传播
        print(f"\n[Seed {seed} - Step 2.5] Model Validation")
        try:
            # 测试生成器
            print("验证生成器前向传播...")
            condition_test = condition.unsqueeze(0).to(device)
            x_0_test = x_0.unsqueeze(0).to(device)
            t_test = torch.tensor([500], device=device)
            x_t_test, noise_test = model.add_noise(x_0_test, t_test)
            output_test = model(x_t_test, t_test, condition_test)
            print(f"生成器输入形状: {x_t_test.shape}, 输出形状: {output_test.shape}")

            # 测试判别器 (conditionally)
            if config['USE_DISCRIMINATOR']:
                print("\n验证判别器前向传播...")
                # --- 修复判别器调用 --- 
                # 1. 从 condition_test 中提取 g_t
                g_t_test = condition_test[:, :, :, 0] # Shape: [batch, M, T]

                # 2. 从生成器输出 (output_test) 中提取预测的 delta_g
                delta_g_hat_test = output_test[:, :, :, 1] # Shape: [batch, M, T]

                # 3. 从真实数据 (x_0_test) 中提取真实的 delta_g
                delta_g_real_test = x_0_test[:, :, :, 1] # Shape: [batch, M, T]

                # 4. 计算生成的 g_hat 和真实的 g_hat
                g_hat_fake_test = g_t_test + delta_g_hat_test # Shape: [batch, M, T]
                g_hat_real_test = g_t_test + delta_g_real_test # Shape: [batch, M, T]

                # 5. 准备判别器的输入 (拼接 g_hat 和 g_t)
                #   需要增加通道维度 (dim=1)
                disc_input_fake_test = torch.cat([g_hat_fake_test.unsqueeze(1), g_t_test.unsqueeze(1)], dim=1) # Shape: [batch, 2, M, T]
                disc_input_real_test = torch.cat([g_hat_real_test.unsqueeze(1), g_t_test.unsqueeze(1)], dim=1) # Shape: [batch, 2, M, T]

                # 6. 使用正确的单个拼接输入调用判别器
                fake_validity = discriminator(disc_input_fake_test)
                real_validity = discriminator(disc_input_real_test)
                # --- 修复结束 --- 

                print(f"判别器对假样本的输出: {fake_validity.item():.4f}, 对真样本的输出: {real_validity.item():.4f}")

            print("模型验证成功!")
        except Exception as e:
            print(f"模型验证失败: {e}")
            raise

        # 可选：将模型转为混合精度训练
        use_amp = False # Reset for each seed
        if torch.cuda.is_available():
            try:
                from torch.cuda.amp import autocast, GradScaler
                use_amp = True
                scaler = torch.amp.GradScaler()
                print("Enabling automatic mixed precision training")
            except ImportError:
                use_amp = False
                print("Automatic mixed precision training not available, using full precision")
        else:
            use_amp = False

        # --- 定义特定于种子的模型和检查点目录 ---
        seed_model_dir = os.path.join(model_base_dir, f"seed_{seed}")
        seed_checkpoint_dir = os.path.join(seed_model_dir, "checkpoints")
        os.makedirs(seed_model_dir, exist_ok=True)
        os.makedirs(seed_checkpoint_dir, exist_ok=True)

        # --- 修改文件名以包含种子并使用新的目录结构 ---
        best_model_path = os.path.join(seed_model_dir, "best_model.pth")
        final_model_path = os.path.join(seed_model_dir, "final_model.pth")
        checkpoint_prefix = os.path.join(seed_checkpoint_dir, "epoch_") # 不再包含种子，只包含epoch前缀

        # --- 修改图片文件名以包含种子并使用子目录 ---
        disc_eval_path = os.path.join(image_base_dir, "discriminator_evaluations", f"seed_{seed}.png")
        vol_stoch_path = os.path.join(image_base_dir, "stochasticity_comparisons", f"seed_{seed}.png")
        smooth_comp_path = os.path.join(image_base_dir, "smoothing_comparisons", f"seed_{seed}.png")
        vol_3d_path = os.path.join(image_base_dir, "3d_plots", f"seed_{seed}.png")
        # pred_dir 不再需要，因为 visualize_specific_predictions 会处理

        # 检查是否存在预训练模型 (按种子检查 - 使用 final_model_path 检查最终保存的模型)
        if os.path.exists(final_model_path):
            if config['FORCE_RETRAIN']:
                print(f"\n[Seed {seed} - Step 3.1] 检测到模型文件，但 FORCE_RETRAIN=True，强制重新训练。")
                do_training = True
            else:
                print(f"\n[Seed {seed} - Step 3.1] 加载预训练模型: {final_model_path}")
                try:
                    from torch.serialization import safe_globals
                    with safe_globals(['pandas._libs.tslibs.timestamps._unpickle_timestamp']):
                        checkpoint = torch.load(final_model_path)
                except (ImportError, AttributeError):
                    checkpoint = torch.load(final_model_path, weights_only=False)
                
                try:
                    model.load_state_dict(checkpoint['generator'])
                    if config['USE_DISCRIMINATOR'] and 'discriminator' in checkpoint and discriminator is not None:
                        # discriminator.load_state_dict(checkpoint['discriminator']) # Commented out to avoid loading potentially incompatible weights
                        print("生成器模型加载成功，已找到判别器权重但已注释掉加载。")
                    elif config['USE_DISCRIMINATOR']:
                        print("警告：加载了生成器，但检查点中无判别器状态或判别器未初始化。将重新训练。")
                        do_training = True # Need to retrain if D state is missing but needed
                    else:
                         print("生成器模型加载成功！（判别器已禁用）")
                    
                    if not ('do_training' in locals() and do_training is True): # Avoid overwriting if retraining forced above
                        do_training = False # Skip training if loading successful
                        print("跳过训练阶段。")
                        
                except KeyError as e:
                     print(f"加载模型失败：检查点缺少键 {e}。将重新训练。")
                     do_training = True
                except RuntimeError as e:
                     print(f"加载模型失败：状态字典不匹配 {e}。将重新训练。")
                     do_training = True
                except Exception as e:
                     print(f"加载模型时发生未知错误：{e}。将重新训练。")
                     do_training = True
        else:
            print(f"\n[Seed {seed} - Step 3.1] 未找到预训练模型 ({final_model_path})，将进行训练")
            do_training = True

        # 训练模型
        if do_training:
            print(f"\n[Seed {seed} - Step 3.2] Model Training")
            # 将超参数传递给 train 函数
            model, discriminator = train(
                model,
                discriminator,
                train_dataloader,
                test_dataloader,
                epochs=config['epochs'],
                device=device,
                save_interval=config['save_interval'],
                best_model_save_path=best_model_path,
                checkpoint_save_prefix=checkpoint_prefix,
                # Optimizer & Scheduler Params
                lr_G = config['lr_G'], max_lr_G = config['max_lr_G'], weight_decay_G = config['weight_decay_G'],
                lr_D = config['lr_D'], max_lr_D = config['max_lr_D'], weight_decay_D = config['weight_decay_D'],
                scheduler_pct_start = config['scheduler_pct_start'], scheduler_div_factor = config['scheduler_div_factor'], scheduler_final_div_factor = config['scheduler_final_div_factor'],
                # Loss Weights & Training Params
                initial_calendar_weight=config['initial_calendar_weight'], target_calendar_weight=config['target_calendar_weight'],
                initial_vertical_weight=config['initial_vertical_weight'], target_vertical_weight=config['target_vertical_weight'],
                initial_butterfly_weight=config['initial_butterfly_weight'], target_butterfly_weight=config['target_butterfly_weight'],
                initial_smooth_weight=config['initial_smooth_weight'], target_smooth_weight=config['target_smooth_weight'],
                # --- Pass Weighted Loss Params ---
                use_weighted_loss=config['use_weighted_loss'],
                extreme_return_threshold=config['extreme_return_threshold'],
                extreme_event_weight=config['extreme_event_weight'],
                # --- Pass Smoothness Coefficients from config ---
                smooth_coef_order1=config['smooth_coef_order1'],
                smooth_coef_order2=config['smooth_coef_order2'],
                smooth_coef_order3=config['smooth_coef_order3'],
                # ---------------------------------------------
                gan_loss_weight = config['gan_loss_weight'],
                gp_weight = config['gp_weight'],
                val_arb_penalty_scale = config['val_arb_penalty_scale'],
                weight_transition_epochs=config['weight_transition_epochs'],
                # Training Process Params
                patience_limit=config['patience_limit'],
                gradient_accumulation_steps = config['gradient_accumulation_steps'],
                clip_norm_G = config['clip_norm_G'], clip_norm_D = config['clip_norm_D'],
                disc_train_ratio = config['disc_train_ratio'],
                USE_DISCRIMINATOR=config['USE_DISCRIMINATOR']
            )

            # 保存最终模型 (按种子保存) - 这一步保留，以防需要最终状态
            print(f"\n[Seed {seed} - Step 4] Model Saving")
            save_dict = {
                'generator': model.state_dict(),
                'config': config # <-- 同时保存 config 字典
            }
            if config['USE_DISCRIMINATOR']: # 使用 config 检查
                save_dict['discriminator'] = discriminator.state_dict()
            torch.save(save_dict, final_model_path)
            print(f"Models saved to: {final_model_path}")

        # 释放训练数据内存
        del train_dataloader
        gc.collect()
        torch.cuda.empty_cache()

        # 使用测试集进行评估
        print(f"\n[Seed {seed} - Step 5] Test Set Evaluation")

        print("在测试集上执行基本评估...")
        num_eval_samples = min(200, len(test_dataset))
        eval_indices = np.random.choice(len(test_dataset), num_eval_samples, replace=False)
        total_mse = 0
        model.eval() # Set model to evaluation mode

        for idx in eval_indices:
            # ✅ FIX: Unpack all three return values from dataset
            condition, real_x_0, _ = test_dataset[idx]
            condition = condition.unsqueeze(0).to(device)
            real_x_0 = real_x_0.unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model.sample(condition, device, num_steps=30, eta=0.5)
                pred_delta_g = pred[0, :, :, 1]
                actual_delta_g = real_x_0[0, :, :, 1]
                mse = F.mse_loss(pred_delta_g, actual_delta_g).item()
                total_mse += mse
        avg_mse = total_mse / num_eval_samples
        print(f"测试集上的平均MSE (种子 {seed}): {avg_mse:.6f}")

        # Step 5 from diffusion his.py: Sample Generation and Evaluation (基于 test_dataset[0])
        print(f"\n[Seed {seed} - Step 5.1] Sample Generation and Evaluation (History Features)") # Renamed Step
        try:
            if len(test_dataset) > 0:
                # ✅ FIX: Unpack all three return values
                condition, real_x_0, _ = test_dataset[0]
                condition = condition.unsqueeze(0).to(device)
                real_x_0 = real_x_0.unsqueeze(0).to(device)
                condition = torch.nan_to_num(condition, nan=0.0)
                condition = torch.clamp(condition, min=-10.0, max=10.0)

                print(f"Condition tensor shape for history eval: {condition.shape}")
                print("Sampling with different stochasticity parameters (history feature)...")
                samples = []
                eta_values = [0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]

                for eta_hist in eta_values:
                    print(f"\n使用随机性参数 eta={eta_hist} 进行采样 (history feature)")
                    start_time = time.time()
                    x_0_sample = model.sample(condition, device, num_steps=100, eta=eta_hist)
                    sample_time = time.time() - start_time
                    print(f"采样完成，用时: {sample_time:.2f}秒")
                    x_0_sample = torch.nan_to_num(x_0_sample, nan=0.0)
                    x_0_sample = torch.clamp(x_0_sample, min=-10.0, max=10.0)
                    samples.append(x_0_sample)

                print("\n使用判别器评估生成质量 (history feature)...")
                scores = [] # Initialize scores list
                if config['USE_DISCRIMINATOR']: # 使用 config 中的值
                    discriminator.eval()
                    real_Δg = real_x_0[0, :, :, 1].unsqueeze(0).unsqueeze(0).to(device)
                    real_Δg_eval = real_Δg # Use for evaluation call
                    condition_eval = condition # Use for evaluation call
                    # 先计算所有分数
                    for sample in samples:
                        sample_Δg_eval = sample[0, :, :, 1].unsqueeze(0).unsqueeze(0).to(device)
                        
                        # --- 准备 evaluate_quality 的新输入 --- 
                        g_t_eval = condition_eval[0, :, :, 0].to(device) # [M, T]
                        generated_g_hat_eval = g_t_eval + sample_Δg_eval.squeeze(0).squeeze(0) # [M, T]
                        real_g_hat_eval = g_t_eval + real_Δg.squeeze(0).squeeze(0) # [M, T]

                        quality_score, relative_score = discriminator.evaluate_quality(
                            generated_g_hat_eval, # Pass generated g_hat
                            g_t_eval,             # Pass g_t
                            real_g_hat=real_g_hat_eval # Pass real g_hat
                        )
                        scores.append(quality_score)
                        print(f"eta={eta_values[len(scores)-1]} 采样质量分数: {quality_score:.4f} (相对真实: {relative_score:.4f})") # 打印分数
                else:
                    print("判别器已禁用，跳过质量评估。将使用第一个样本 (eta=0.0) 作为最佳样本。")
                    scores = [1.0] + [0.0] * (len(samples) - 1) # Assign score 1 to first sample, 0 otherwise

                print("\n处理生成结果并可视化所有 eta 对应的表面 (history feature)...")
                
                # --- 先计算所有样本的全局 vmin 和 vmax --- 
                global_vmin = float('inf')
                global_vmax = float('-inf')
                if samples: # 确保 samples 列表不为空
                    for sample_for_cmap in samples:
                        g_t_cmap_np = condition[0, :, :, 0].detach().cpu().numpy()
                        delta_g_cmap_np = sample_for_cmap[0, :, :, 1].detach().cpu().numpy()
                        sigma_cmap = np.exp(g_t_cmap_np + delta_g_cmap_np)
                        sigma_cmap = np.clip(sigma_cmap, 0.01, 2.0)
                        global_vmin = min(global_vmin, np.nanmin(sigma_cmap))
                        global_vmax = max(global_vmax, np.nanmax(sigma_cmap))
                    # 添加一个小的缓冲区，避免 vmin 和 vmax 完全相等
                    if global_vmax - global_vmin < 1e-6:
                        global_vmax += 1e-6 
                    print(f"动态计算的颜色范围: vmin={global_vmin:.4f}, vmax={global_vmax:.4f}")
                else:
                    # 如果没有样本，使用默认值
                    global_vmin, global_vmax = 0.0, 1.0
                    print("警告：无法计算动态颜色范围，使用默认 [0, 1]")
                # --- 全局颜色范围计算结束 ---
                
                # --- 创建包含所有 eta 表面的子图网格 (强制 3x3) --- 
                n_rows, n_cols = 3, 3
                fig_all_etas, axes_all_etas = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5, n_rows * 4)) # 创建 3x3 子图网格
                axes_all_etas = axes_all_etas.flatten() # 展平以便索引
                
                # 确保处理的 eta 数量不超过 9
                num_etas_to_plot = min(len(eta_values), n_rows * n_cols)
                
                for i in range(num_etas_to_plot):
                    eta_hist = eta_values[i]
                    sample = samples[i]
                    score = scores[i] if scores else 'N/A'
                    
                    ax = axes_all_etas[i]
                    # 计算 sigma (M, T) -> (11, 9)
                    sigma = np.exp(condition[0, :, :, 0].detach().cpu().numpy() + sample[0, :, :, 1].detach().cpu().numpy())
                    sigma = np.clip(sigma, 0.01, 2.0)
                    
                    # 转置 sigma 以便 imshow 将 m 映射到 X 轴, tau 映射到 Y 轴: (T, M) -> (9, 11)
                    sigma_transposed = sigma.T
                    
                    # 更新 extent 以匹配新轴: [x_min, x_max, y_min, y_max]
                    extent = [m_grid[0], m_grid[-1], tau_grid[0], tau_grid[-1]]
                    
                    # Use the pre-calculated score from the scores list
                    current_score = scores[i] if i < len(scores) else np.nan # Get score for this eta
                    current_score_display = f'{current_score:.4f}' if isinstance(current_score, float) else 'N/A' # Format for display
                        
                    im = ax.imshow(sigma_transposed, extent=extent, aspect='auto', origin='lower', vmin=0, vmax=1.0)
                    fig_all_etas.colorbar(im, ax=ax, label="Volatility", shrink=0.8)
                    ax.set_title(f"Generated Surface (eta={eta_hist}, score={current_score_display})") # Use display string
                    ax.set_xlabel("Moneyness (m)") # 更新 X 轴标签
                    ax.set_ylabel("Time to Maturity (tau)") # 更新 Y 轴标签

                # 隐藏多余的子图（如果网格大于 eta 数量）
                for j in range(num_etas_to_plot, n_rows * n_cols):
                    axes_all_etas[j].axis('off')
                    
                plt.tight_layout()

                # --- 继续选择最佳样本并进行后续处理 --- 
                best_idx = np.argmax(scores)
                best_sample = samples[best_idx]
                best_score = scores[best_idx]
                best_eta = eta_values[best_idx]
                print(f"最佳样本来自 eta={best_eta}，判别器评分: {best_score:.4f}")

                R_t_plus_1 = best_sample[0, :, :, 0].detach().cpu().numpy()
                Δg_t = best_sample[0, :, :, 1].detach().cpu().numpy()
                g_t = condition[0, :, :, 0].detach().cpu().numpy()
                g_t_plus_1 = g_t + Δg_t
                g_t_plus_1 = np.clip(g_t_plus_1, -10, 2)
                sigma_t_plus_1 = np.exp(g_t_plus_1)
                sigma_t_plus_1 = np.clip(sigma_t_plus_1, 0.01, 2.0)

                print(f"R_t_plus_1 shape (history eval): {R_t_plus_1.shape}")
                print(f"Δg_t shape (history eval): {Δg_t.shape}")
                print(f"g_t shape (history eval): {g_t.shape}")
                print(f"sigma_t_plus_1 shape (history eval): {sigma_t_plus_1.shape}")

                print("应用多级平滑 (history feature)...")
                sigma_t_plus_1_smooth = gaussian_filter(sigma_t_plus_1, sigma=0.8)
                sigma_t_plus_1_median = median_filter(sigma_t_plus_1, size=2)
                sigma_t_plus_1_edge_preserving = gaussian_filter(sigma_t_plus_1_median, sigma=0.5)
                for i in range(len(m_grid)):
                    sigma_t_plus_1_smooth[i, :] = gaussian_filter(sigma_t_plus_1_smooth[i, :], sigma=0.3)
                center_weight = np.ones_like(sigma_t_plus_1)
                edge_idx_m = [0, 1, -2, -1]
                edge_idx_tau = [0, 1, -2, -1]
                for i in edge_idx_m: center_weight[i, :] = 0.7
                for j in edge_idx_tau: center_weight[:, j] = 0.7
                final_sigma = center_weight * sigma_t_plus_1_smooth + (1-center_weight) * sigma_t_plus_1_edge_preserving
                final_sigma = np.clip(final_sigma, 0.01, 2.0)

                # --- Plot all eta surfaces in a 3x3 grid ---
                print("绘制所有 eta 对应的 2D 波动率表面网格图...")
                n_rows, n_cols = 3, 3 # Define grid size
                # Limit eta values to plot if more than 9 are provided
                num_etas_to_plot = min(len(eta_values), n_rows * n_cols) 
                
                fig_all_etas, axes_all_etas = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5, n_rows * 4))
                axes_all_etas = axes_all_etas.flatten() # Flatten for easy indexing

                for i in range(num_etas_to_plot):
                    eta_hist = eta_values[i]
                    sample = samples[i]
                    ax = axes_all_etas[i] # Select the subplot

                    # Calculate sigma for plotting
                    g_t_plot_np = condition[0, :, :, 0].detach().cpu().numpy() # Shape [M, T]
                    sample_delta_g_np = sample[0, :, :, 1].detach().cpu().numpy() # Shape [M, T]
                    sigma = np.exp(g_t_plot_np + sample_delta_g_np)
                    sigma = np.clip(sigma, 0.01, 2.0)
                    
                    # --- Prepare arguments for evaluate_quality --- 
                    g_t_plot = condition[0, :, :, 0].to(device)     # Shape [M, T]
                    sample_delta_g = sample[0, :, :, 1].to(device) # Shape [M, T]
                    generated_g_hat_plot = g_t_plot + sample_delta_g  # Shape [M, T]
                    
                    real_delta_g_plot = real_Δg_eval.squeeze(0).squeeze(0).to(device) # Shape [M, T]
                    real_g_hat_plot = g_t_plot + real_delta_g_plot      # Shape [M, T]
                    
                    # Calculate the score for the current sample
                    current_score, current_relative_score = 0.0, 0.0 # Default values
                    if config['USE_DISCRIMINATOR']:
                        try:
                            # Pass tensors without batch dimension if evaluate_quality expects [M, T]
                            current_score, current_relative_score = discriminator.evaluate_quality(
                                generated_g_hat_plot, # Shape [M, T]
                                g_t_plot,             # Shape [M, T]
                                real_g_hat=real_g_hat_plot # Shape [M, T]
                            )
                        except Exception as eval_err:
                            print(f"Error evaluating quality for eta={eta_hist}: {eval_err}")
                    # --- End argument preparation ---

                    # Plotting on the selected subplot (ax)
                    im = ax.imshow(sigma.T, extent=[m_grid[0], m_grid[-1], tau_grid[0], tau_grid[-1]], 
                                   aspect='auto', origin='lower', 
                                   vmin=global_vmin, vmax=global_vmax) # 使用动态范围
                    fig_all_etas.colorbar(im, ax=ax, label="Volatility", shrink=0.8) # Add colorbar to the figure relative to the subplot
                    
                    title_text = f"eta={eta_hist}"
                    if config['USE_DISCRIMINATOR']: # 使用 config 中的值
                         title_text += f", score={current_score:.4f} ({current_relative_score:.2f} rel)"
                    ax.set_title(title_text)
                    ax.set_xlabel("Moneyness") # Corrected Label
                    ax.set_ylabel("Time to Maturity") # Corrected Label

                # Hide unused subplots
                for j in range(num_etas_to_plot, n_rows * n_cols):
                    axes_all_etas[j].axis('off')

                plt.tight_layout()
                plt.savefig(vol_stoch_path, dpi=300) # 使用包含种子的路径
                print(f"不同随机性参数比较图已保存至: {vol_stoch_path}")
                plt.close(fig_all_etas) # Close the figure
                # --- End of 3x3 grid plotting ---

                # --- 修改绘图调用以传递完整的路径 --- 
                fig, ax = plot_volatility_comparison(sigma_t_plus_1, sigma_t_plus_1_smooth, sigma_t_plus_1_edge_preserving, final_sigma, save_path=smooth_comp_path)

                # Calculate dynamic color limits based on the final_sigma data
                plot_vmin = np.nanmin(final_sigma)
                plot_vmax = np.nanmax(final_sigma)
                # Add a small buffer if min and max are very close
                if plot_vmax - plot_vmin < 1e-6:
                    plot_vmax += 1e-6
                print(f"使用动态颜色范围绘图: vmin={plot_vmin:.4f}, vmax={plot_vmax:.4f}")

                fig, ax = plot_3d_volatility_surface(m_grid, tau_grid, final_sigma, title=f"Optimized Volatility Surface (Seed {seed}, Best Eta {best_eta})", save_path=vol_3d_path, vmin=plot_vmin, vmax=plot_vmax) # <<< CORRECTED CALL with dynamic vmin/vmax
                # No need to check fig is None or save/close here, the function handles it
                # if fig is not None: # 检查绘图是否成功
                #     plt.savefig(vol_3d_path, dpi=300) # 使用包含种子的路径
                #     print(f"历史评估特征的 3D 图已保存至: {vol_3d_path}")
                #     plt.close(fig)
                # else:
                #     print(f"3D 绘图失败，跳过保存 (种子 {seed})。")
            else:
                print(f"测试集为空 (种子 {seed})，无法执行历史评估功能。")
        except Exception as e:
            print(f"历史评估特征的采样或可视化过程出错 (种子 {seed}): {e}")
            import traceback
            traceback.print_exc()

        # --- 新增评估步骤: 量化套利和形状 --- 
        print(f"\n[Seed {seed} - Step 5.2] Quantitative Arbitrage and Shape Evaluation") # Renamed Step
        all_arb_violations_gen = []
        all_arb_violations_real = [] # <<< Added list for real data violations
        all_shape_stats_gen = []
        all_shape_stats_real = []
        
        # 预计算评估所需的固定张量
        m_tensor_eval = torch.tensor(m_grid, dtype=torch.float32, device=device)[:, None]
        tau_tensor_eval = torch.tensor(tau_grid, dtype=torch.float32, device=device)[None, :]

        # 使用 DataLoader 进行批量评估
        eval_dataloader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)
        eval_pbar = tqdm(eval_dataloader, desc="Evaluating Arbitrage & Shape")

        for condition_batch, real_x_0_batch, _ in eval_pbar:
            condition_batch = condition_batch.to(device)
            real_x_0_batch = real_x_0_batch.to(device)
            
            with torch.no_grad():
                # 生成预测样本 (使用确定性采样 eta=0 获取代表性样本)
                pred_x_0_batch = model.sample(condition_batch, device, num_steps=config['ddim_steps_eval'], eta=0.0)
                
                # 获取预测和真实的 sigma 曲面 (批量)
                g_t_batch = condition_batch[:, :, :, 0]
                
                # 预测 sigma
                delta_g_pred_batch = pred_x_0_batch[:, :, :, 1]
                g_hat_batch = g_t_batch + delta_g_pred_batch
                sigma_hat_batch = torch.exp(torch.clamp(g_hat_batch, min=-5.0, max=5.0))
                
                # 真实 sigma
                delta_g_real_batch = real_x_0_batch[:, :, :, 1]
                g_real_batch = g_t_batch + delta_g_real_batch
                sigma_real_batch = torch.exp(torch.clamp(g_real_batch, min=-5.0, max=5.0))
                
                # 批量计算套利违规
                arb_violations_gen_list = quantify_arbitrage_violations(sigma_hat_batch, m_tensor_eval, tau_tensor_eval, device)
                all_arb_violations_gen.extend(arb_violations_gen_list)
                
                arb_violations_real_list = quantify_arbitrage_violations(sigma_real_batch, m_tensor_eval, tau_tensor_eval, device)
                all_arb_violations_real.extend(arb_violations_real_list)
                
                # 批量计算形状统计
                shape_stats_gen_list = calculate_shape_statistics(sigma_hat_batch, m_grid, tau_grid)
                all_shape_stats_gen.extend(shape_stats_gen_list)

                shape_stats_real_list = calculate_shape_statistics(sigma_real_batch, m_grid, tau_grid)
                all_shape_stats_real.extend(shape_stats_real_list)

        # --- 聚合和报告结果 --- 
        # 1. 套利违规
        avg_arb_violations = {}
        avg_arb_violations_real = {} # <<< Added dict for real averages
        
        # Helper function to calculate averages
        def calculate_avg_violations(violations_list):
            avg_dict = {}
            if not violations_list:
                return avg_dict
            keys = violations_list[0].keys()
            for key in keys:
                valid_values = [d[key] for d in violations_list if d is not None and key in d and not np.isnan(d[key])]
                if valid_values:
                    avg_dict[key] = np.mean(valid_values)
                else:
                    avg_dict[key] = 0 # 或者 np.nan
            return avg_dict

        avg_arb_violations_gen = calculate_avg_violations(all_arb_violations_gen)
        avg_arb_violations_real = calculate_avg_violations(all_arb_violations_real)

        # --- Updated Reporting --- 
        print("\n--- 平均套利违规指标对比 ---")
        print(f"| {'指标':<30} | {'生成值':<15} | {'真实值':<15} |")
        print(f"|{'-'*32}|{'-'*17}|{'-'*17}|")
        print(f"| {'日历价差违规率':<30} | {avg_arb_violations_gen.get('calendar_violation_rate', 0):<15.4f} | {avg_arb_violations_real.get('calendar_violation_rate', 0):<15.4f} |")
        print(f"| {'垂直价差违规率':<30} | {avg_arb_violations_gen.get('vertical_violation_rate', 0):<15.4f} | {avg_arb_violations_real.get('vertical_violation_rate', 0):<15.4f} |")
        print(f"| {'蝶式价差违规率':<30} | {avg_arb_violations_gen.get('butterfly_violation_rate', 0):<15.4f} | {avg_arb_violations_real.get('butterfly_violation_rate', 0):<15.4f} |")
        print(f"| {'平均日历违规幅度':<30} | {avg_arb_violations_gen.get('avg_calendar_violation_magnitude', 0):<15.6f} | {avg_arb_violations_real.get('avg_calendar_violation_magnitude', 0):<15.6f} |")
        print(f"| {'平均垂直违规幅度':<30} | {avg_arb_violations_gen.get('avg_vertical_violation_magnitude', 0):<15.6f} | {avg_arb_violations_real.get('avg_vertical_violation_magnitude', 0):<15.6f} |")
        print(f"| {'平均蝶式违规幅度':<30} | {avg_arb_violations_gen.get('avg_butterfly_violation_magnitude', 0):<15.6f} | {avg_arb_violations_real.get('avg_butterfly_violation_magnitude', 0):<15.6f} |")
        print(f"|{'-'*32}|{'-'*17}|{'-'*17}|")
        
        # 2. 形状统计量
        if all_shape_stats_gen and all_shape_stats_real:
            print("\n--- 形状统计量对比 (均值 ± 标准差) ---")
            for key in ['skew', 'convexity']:
                stats_gen = np.array([d[key] for d in all_shape_stats_gen]) # Shape [num_samples, T]
                stats_real = np.array([d[key] for d in all_shape_stats_real]) # Shape [num_samples, T]
                
                # 计算每个到期时间点的均值和标准差
                mean_gen = np.nanmean(stats_gen, axis=0)
                std_gen = np.nanstd(stats_gen, axis=0)
                mean_real = np.nanmean(stats_real, axis=0)
                std_real = np.nanstd(stats_real, axis=0)
                
                print(f"\n  {key.capitalize()}:")
                for j, tau_val in enumerate(tau_grid):
                    print(f"    Tau={tau_val:.4f}: Real={mean_real[j]:.4f}±{std_real[j]:.4f}, Gen={mean_gen[j]:.4f}±{std_gen[j]:.4f}")

            # ATM 期限结构对比 (只比较均值)
            atm_gen = np.array([d['atm_vol_term_structure'] for d in all_shape_stats_gen])
            atm_real = np.array([d['atm_vol_term_structure'] for d in all_shape_stats_real])
            mean_atm_gen = np.nanmean(atm_gen, axis=0)
            mean_atm_real = np.nanmean(atm_real, axis=0)
            print(f"\n  ATM Vol Term Structure (Mean):")
            print(f"    Tau: {np.round(tau_grid, 4)}")
            print(f"    Real: {np.round(mean_atm_real, 4)}")
            print(f"    Gen:  {np.round(mean_atm_gen, 4)}")
        else:
            print("\n未能计算形状统计量。")
        # --- 结束新增评估步骤 ---

        # === 新增：详细指标计算 ===
        detailed_log_data = {}
        # 1. 套利指标 (均值和标准差)
        arb_keys = list(all_arb_violations_gen[0].keys()) if all_arb_violations_gen else []
        for key in arb_keys:
            gen_values = [d[key] for d in all_arb_violations_gen if d is not None and key in d and not np.isnan(d[key])]
            real_values = [d[key] for d in all_arb_violations_real if d is not None and key in d and not np.isnan(d[key])]
            # 构造列名 (例如: ArbCalendarRate_Mean_Gen, ArbCalendarRate_Std_Gen)
            base_name = f"Arb{key.replace('_violation', '').replace('_magnitude','Mag').replace('_', ' ').title().replace(' ', '')}"
            detailed_log_data[f"{base_name}_Mean_Gen"] = np.mean(gen_values) if gen_values else 0
            detailed_log_data[f"{base_name}_Std_Gen"] = np.std(gen_values) if gen_values else 0
            detailed_log_data[f"{base_name}_Mean_Real"] = np.mean(real_values) if real_values else 0
            detailed_log_data[f"{base_name}_Std_Real"] = np.std(real_values) if real_values else 0

        # 2. 形状统计指标 (每个 Tau 的均值和标准差)
        shape_keys = ['skew', 'convexity', 'atm_vol_term_structure']
        if all_shape_stats_gen and all_shape_stats_real:
            try:
                gen_stats_df = pd.DataFrame(all_shape_stats_gen)
                real_stats_df = pd.DataFrame(all_shape_stats_real)
                for key in shape_keys:
                    # 将每个样本的列表/数组堆叠起来
                    gen_array = np.stack(gen_stats_df[key].dropna().values) # Shape [num_samples, T]
                    real_array = np.stack(real_stats_df[key].dropna().values) # Shape [num_samples, T]
                    # 计算每个 tau 的均值和标准差
                    mean_gen_per_tau = np.nanmean(gen_array, axis=0)
                    std_gen_per_tau = np.nanstd(gen_array, axis=0)
                    mean_real_per_tau = np.nanmean(real_array, axis=0)
                    std_real_per_tau = np.nanstd(real_array, axis=0)
                    # 记录到字典
                    for j, tau_val in enumerate(tau_grid):
                        tau_str = f"T{j}" # 使用索引作为后缀，更简洁
                        base_name = f"Shape{key.replace('_vol_term_structure','ATM').capitalize()}{tau_str}"
                        detailed_log_data[f"{base_name}_Mean_Gen"] = mean_gen_per_tau[j]
                        detailed_log_data[f"{base_name}_Std_Gen"] = std_gen_per_tau[j]
                        detailed_log_data[f"{base_name}_Mean_Real"] = mean_real_per_tau[j]
                        detailed_log_data[f"{base_name}_Std_Real"] = std_real_per_tau[j]
            except Exception as e_detail_stats:
                print(f"处理详细形状统计时出错: {e_detail_stats}")
        # === 结束详细指标计算 ===

        # 检查当前种子是否为最佳
        if avg_mse < lowest_avg_mse:
            lowest_avg_mse = avg_mse
            best_seed = seed
            print(f"*** 新的最佳种子: {best_seed} (MSE: {lowest_avg_mse:.6f}) ***")


        # --- 添加 Excel 日志记录 --- 
        print(f"[Seed {seed} - Step 7] Logging results to CSV") # Changed Excel to CSV
        csv_log_file = "experiment_log.csv" # Changed extension
        
        # --- Define prioritized column order ---
        prioritized_columns = [
            'Timestamp', 'Seed', 'USE_DISCRIMINATOR', 'FORCE_RETRAIN', 
            # Key Weights
            'Target Smooth Weight', 'Target Calendar Weight', 'Target Vertical Weight', 'Target Butterfly Weight', 
            'GAN Loss Weight', 'Val Arb Penalty Scale',
            'Initial Smooth Weight', 'Initial Calendar Weight', 'Initial Vertical Weight', 'Initial Butterfly Weight',
            # --- Use config values for coefficients ---
            'Smooth Coef Order 1', 'Smooth Coef Order 2', 'Smooth Coef Order 3',
            # ---------------------------------------
            # Performance
            'Avg Test MSE', 
            # Other Training Params
            'Epochs', 'Batch Size', 'Patience Limit', 'Grad Accum Steps',
            'LR Gen Initial', 'Max LR Gen', 'WD Gen', 'LR Disc Initial', 'Max LR Disc', 'WD Disc',
            'Scheduler Pct Start', 'Scheduler Div Factor', 'Scheduler Final Div Factor', 
            'Weight Transition Epochs', 'GP Weight', 'Disc Train Ratio', 
            'Clip Norm Gen', 'Clip Norm Disc',
            # Data Params
            'Use Smoothing (Dataset)', 'Split Date', 'DDIM Eta (Default)', 'DDIM Steps (Eval)',
            'Num Workers', 'pin_memory' # Keep these last or remove if not needed
        ]
        # Dynamically add metric columns (will be appended after prioritized ones)
        metric_columns_gen = []
        metric_columns_real = []
        
        log_data = {
            'Timestamp': pd.Timestamp.now(),
            'Seed': config['seed'],
            'USE_DISCRIMINATOR': config.get('USE_DISCRIMINATOR', False), # Use .get for safety
            'FORCE_RETRAIN': config.get('FORCE_RETRAIN', False),
            'Epochs': config.get('epochs'),
            'Batch Size': config.get('batch_size'),
            'Num Workers': config.get('num_workers', 0),
            'Use Smoothing (Dataset)': config.get('use_smoothing_dataset', True),
            'Split Date': config.get('split_date'),
            'DDIM Eta (Default)': config.get('ddim_eta_default', 0.3),
            'DDIM Steps (Eval)': config.get('ddim_steps_eval', 200),
            # Training parameters from config
            'LR Gen Initial': config.get('lr_G'), 'Max LR Gen': config.get('max_lr_G'), 'WD Gen': config.get('weight_decay_G'),
            'LR Disc Initial': config.get('lr_D') if config.get('USE_DISCRIMINATOR') else np.nan, 
            'Max LR Disc': config.get('max_lr_D') if config.get('USE_DISCRIMINATOR') else np.nan, 
            'WD Disc': config.get('weight_decay_D') if config.get('USE_DISCRIMINATOR') else np.nan,
            'Scheduler Pct Start': config.get('scheduler_pct_start'),
            'Scheduler Div Factor': config.get('scheduler_div_factor'),
            'Scheduler Final Div Factor': config.get('scheduler_final_div_factor'),
            'Grad Accum Steps': config.get('gradient_accumulation_steps'),
            'Clip Norm Gen': config.get('clip_norm_G'), 'Clip Norm Disc': config.get('clip_norm_D') if config.get('USE_DISCRIMINATOR') else np.nan,
            'Disc Train Ratio': config.get('disc_train_ratio') if config.get('USE_DISCRIMINATOR') else np.nan,
            'Patience Limit': config.get('patience_limit'),
            # Loss Weights from config
            'Initial Calendar Weight': config.get('initial_calendar_weight'), 'Target Calendar Weight': config.get('target_calendar_weight'),
            'Initial Vertical Weight': config.get('initial_vertical_weight'), 'Target Vertical Weight': config.get('target_vertical_weight'),
            'Initial Butterfly Weight': config.get('initial_butterfly_weight'), 'Target Butterfly Weight': config.get('target_butterfly_weight'),
            'Initial Smooth Weight': config.get('initial_smooth_weight'), 'Target Smooth Weight': config.get('target_smooth_weight'),
            'Weight Transition Epochs': config.get('weight_transition_epochs'),
            'GAN Loss Weight': config.get('gan_loss_weight') if config.get('USE_DISCRIMINATOR') else np.nan,
            'GP Weight': config.get('gp_weight') if config.get('USE_DISCRIMINATOR') else np.nan,
            'Val Arb Penalty Scale': config.get('val_arb_penalty_scale'),
            # Performance Metrics
            'Avg Test MSE': avg_mse, # This comes from evaluation, not config
            # Smoothness Penalty Coefficients (Use values from config)
            'Smooth Coef Order 1': config.get('smooth_coef_order1', 1.0), # Use .get with default
            'Smooth Coef Order 2': config.get('smooth_coef_order2', 2.5), # Use .get with default
            'Smooth Coef Order 3': config.get('smooth_coef_order3', 1.0), # Use .get with default
            'pin_memory': config.get('pin_memory', False) # Added pin_memory
        }

        # 添加详细评估指标到 log_data
        log_data.update(detailed_log_data)

        # --- 更新列定义 --- 
        # Dynamically get all metric column names from detailed_log_data
        detailed_metric_columns = sorted(detailed_log_data.keys())

        # --- Define final column order ---
        # Start with prioritized, then add detailed metrics, then any remaining keys
        final_columns = prioritized_columns + detailed_metric_columns
        remaining_keys = [k for k in log_data.keys() if k not in final_columns]
        final_columns.extend(sorted(remaining_keys))

        # 创建当前运行的 DataFrame，并确保所有列都存在
        current_run_df = pd.DataFrame([log_data])
        current_run_df = current_run_df.reindex(columns=final_columns) # Ensure all columns exist and are ordered

        # 尝试读取现有文件并追加，否则创建新文件
        try:
            existing_df = pd.read_csv(csv_log_file)
            # Align columns before concat, fill missing with NaN
            existing_df = existing_df.reindex(columns=final_columns) 
            current_run_df = current_run_df.reindex(columns=final_columns)
            combined_df = pd.concat([existing_df, current_run_df], ignore_index=True)
        except FileNotFoundError:
            print(f"日志文件 {csv_log_file} 不存在，将创建新文件。")
            combined_df = current_run_df # Use the current run as the first entry
        except Exception as e:
             print(f"读取 CSV 文件 {csv_log_file} 时出错: {e}。将创建/覆盖文件。")
             combined_df = current_run_df

        # 写入 CSV 文件
        try:
            # Ensure the DataFrame uses the final desired column order
            combined_df[final_columns].to_csv(csv_log_file, index=False) 
            print(f"结果已记录到: {csv_log_file}")
        except Exception as e:
            print(f"写入 CSV 文件 {csv_log_file} 失败: {e}")
        # --- CSV 日志记录结束 ---

        # --- 原 Step 6 (预测可视化) 现在是 Step 7 --- 
        print(f"\n[Seed {seed} - Step 7] Generating Predictions Visualization") # 更新步骤编号
        # Check if visualize_specific_predictions exists before calling
        if 'visualize_specific_predictions' in globals() and callable(visualize_specific_predictions):
            vis_config = config.get('visualization_params', {}) # Get visualization params if defined
            tau_values = vis_config.get('tau_values', [1/252, 1/52, 1/12, 1/4])
            m_values = vis_config.get('m_values', [0.8, 1.0, 1.2])
            tau_name_map = vis_config.get('tau_name_map', {1/252: "1D", 1/52: "1W", 1/12: "1M", 1/4: "3M"})
            print(f"将生成以下组合的波动率预测可视化 (种子 {seed}):")
            for tau in tau_values:
                tau_name = tau_name_map.get(tau, f"{tau:.4f}")
                for m in m_values:
                    print(f"  - tau={tau_name}, m={m}")
            visualize_specific_predictions(
                test_dataset,
                model,
                device,
                tau_values=tau_values, # Pass specific params
                m_values=m_values,     # Pass specific params
                output_base_dir=image_base_dir,
                seed=seed,
                vis_params=vis_config # Pass the whole sub-dict if needed
            ) 
        else:
            print("警告: 未找到 visualize_specific_predictions 函数，跳过此步骤。")

        # 释放当前种子使用的内存
        del model
        if config.get('USE_DISCRIMINATOR'): # 使用 config 中的值
             if 'discriminator' in locals() and discriminator is not None: # Check if exists
                del discriminator
        if 'condition_test' in locals(): del condition_test
        if 'x_0_test' in locals(): del x_0_test
        if 'x_t_test' in locals(): del x_t_test
        if 'noise_test' in locals(): del noise_test
        if 'output_test' in locals(): del output_test
        if 'eval_indices' in locals(): del eval_indices
        if 'pred' in locals(): del pred
        if 'samples' in locals(): del samples
        if 'best_sample' in locals(): del best_sample
        if 'final_sigma' in locals(): del final_sigma
        # Clean up metric lists
        if 'all_arb_violations_gen' in locals(): del all_arb_violations_gen
        if 'all_arb_violations_real' in locals(): del all_arb_violations_real
        if 'all_shape_stats_gen' in locals(): del all_shape_stats_gen
        if 'all_shape_stats_real' in locals(): del all_shape_stats_real
        if 'log_data' in locals(): del log_data
        if 'current_run_df' in locals(): del current_run_df
        if 'combined_df' in locals(): del combined_df

        gc.collect()
        torch.cuda.empty_cache()

        print(f"\n{'='*20} 完成处理种子: {seed} {'='*20}")

    print("所有种子处理完成!")
    # 报告最佳种子
    if best_seed is not None:
        print(f"\n最佳种子: {best_seed} (最低平均测试MSE: {lowest_avg_mse:.6f})")
    else:
        print("\n未能确定最佳种子 (可能所有种子都运行失败或未计算MSE)。")
    print("=" * 50)

    # --- END OF SCRIPT ---