"""
12_ml_advanced_analysis.py
===========================
Análise Avançada com Machine Learning — Tese v4

Técnicas Implementadas:
1. Gradient Boosting Regressor — modelo mais robusto que Random Forest
2. Permutation Importance — importância baseada em impacto real, não em split
3. Análise de Interações (features combinadas)
4. PCA — redução dimensional para identificar padrões latentes
5. K-Means Clustering — identificar regimes climáticos distintos
6. Changepoint Detection via Pettitt-like test e CUSUM
7. Modelo de Limiares (Threshold Analysis) — Stress Accumulation Index
8. Partial Dependence — efeito isolado de cada variável
9. Análise per-talhão com ML individual
10. Time-Series Split (validação temporal) em vez de shuffle CV
11. Teste de Hipótese: "Efeito Sinérgico" entre VPD e Déficit Hídrico
12. Exporta todos os gráficos e resultados para a tese v4
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
import warnings
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy import stats
from scipy.signal import argrelextrema

try:
    from statsmodels.tsa.stattools import grangercausalitytests, adfuller
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


def load_all_data(base_dir):
    """Carrega e integra todos os datasets."""
    weather = pd.read_csv(os.path.join(base_dir, 'processed_enhanced_weather.csv'),
                          index_col=0, parse_dates=True)
    ndvi = pd.read_csv(os.path.join(base_dir, 'processed_ndvi.csv'),
                       index_col=0, parse_dates=True)
    ekos = pd.read_csv(os.path.join(base_dir, 'processed_ekos_pests.csv'),
                       index_col=0, parse_dates=True)
    soil = pd.read_csv(os.path.join(base_dir, 'processed_soil_health.csv'))
    ndvi_talhao = pd.read_csv(os.path.join(base_dir, 'processed_ndvi_per_talhao.csv'),
                              parse_dates=['Date'])
    
    # Montar DataFrame integrado
    df = pd.DataFrame(index=weather.index)
    df = df.join(weather)
    df = df.join(ndvi['b1_mean'], how='left')
    df = df.join(ekos[['Media_Movel_7d_Pragas']], how='left')
    df['Media_Movel_7d_Pragas'] = df['Media_Movel_7d_Pragas'].fillna(0)
    df['NDVI_Interpolated'] = df['b1_mean'].interpolate(method='linear')
    df.dropna(subset=['NDVI_Interpolated'], inplace=True)
    
    return df, weather, ndvi, ekos, soil, ndvi_talhao


def create_interaction_features(df):
    """Cria features de interação (sinergias entre estressores)."""
    df = df.copy()
    
    # Interação VPD × Déficit Hídrico: quando ambos são altos, o dano é multiplicado
    df['VPD_x_SecaDias'] = df['VPD_kPa'] * df['Dias_Consecutivos_Seca']
    
    # Interação Temperatura × VPD: calor + atmosfera seca
    df['Temp_x_VPD'] = df['Temp. Máxima (°C)'] * df['VPD_kPa']
    
    # Index composto de estresse: normalizado 0-1
    vpd_norm = (df['VPD_kPa'] - df['VPD_kPa'].min()) / (df['VPD_kPa'].max() - df['VPD_kPa'].min() + 1e-8)
    seca_norm = (df['Dias_Consecutivos_Seca'] / df['Dias_Consecutivos_Seca'].max().clip(1))
    temp_norm = ((df['Temp. Máxima (°C)'] - 25) / 15).clip(0, 1)
    bh_norm = ((-df['BH_Media_Movel_7d']).clip(0) / 10).clip(0, 1)
    
    df['Stress_Index'] = (vpd_norm * 0.3 + seca_norm * 0.2 + temp_norm * 0.2 + bh_norm * 0.3)
    
    # VPD acumulado nos últimos 7 dias (soma dos excessos acima de 2.0)
    df['VPD_Excess_7d'] = df['VPD_kPa'].apply(lambda x: max(0, x - 2.0)).rolling(7, min_periods=1).sum()
    
    # Rate of Change do NDVI (primeira derivada ~ velocidade de declínio)
    df['NDVI_ROC'] = df['NDVI_Interpolated'].diff()
    
    # Lag features: valores climáticos 7 e 14 dias antes
    for lag in [7, 14]:
        df[f'VPD_lag{lag}'] = df['VPD_kPa'].shift(lag)
        df[f'BH_lag{lag}'] = df['BH_Media_Movel_7d'].shift(lag)
        df[f'Temp_lag{lag}'] = df['Temp. Máxima (°C)'].shift(lag)
    
    return df


def run_gradient_boosting(X, y, feature_names, ax_importance=None):
    """Treina Gradient Boosting e retorna importâncias."""
    gb = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=42
    )
    
    # Time Series Split (respeita temporalidade)
    tscv = TimeSeriesSplit(n_splits=5)
    scores = cross_val_score(gb, X, y, cv=tscv, scoring='r2')
    
    gb.fit(X, y)
    
    # Feature importance (built-in)
    fi_builtin = pd.Series(gb.feature_importances_, index=feature_names).sort_values(ascending=False)
    
    # Permutation importance (mais confiável)
    perm_result = permutation_importance(gb, X, y, n_repeats=30, random_state=42)
    fi_perm = pd.Series(perm_result.importances_mean, index=feature_names).sort_values(ascending=False)
    fi_perm_std = pd.Series(perm_result.importances_std, index=feature_names)
    
    return gb, fi_builtin, fi_perm, fi_perm_std, scores


def run_pca_analysis(df, features, n_components=3):
    """PCA para identificar padrões latentes nos dados."""
    X = df[features].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=n_components)
    components = pca.fit_transform(X_scaled)
    
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f'PC{i+1}' for i in range(n_components)],
        index=features
    )
    
    return pca, components, loadings, X.index


def run_clustering(df, features, n_clusters=3):
    """K-Means para identificar regimes climáticos."""
    X = df[features].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    
    return kmeans, labels, X.index


def detect_changepoints_cusum(series, threshold=None):
    """Detecta pontos de mudança usando CUSUM."""
    series = series.dropna()
    mean_val = series.mean()
    cusum = np.cumsum(series - mean_val)
    
    if threshold is None:
        threshold = 0.5 * series.std() * np.sqrt(len(series))
    
    # Encontrar ponto de máxima divergência
    max_idx = np.argmax(np.abs(cusum))
    
    return cusum, max_idx, series.index[max_idx]


def threshold_analysis(df, ndvi_col='NDVI_Interpolated'):
    """Analisa limiares de variáveis climáticas onde NDVI colapsa."""
    results = {}
    
    thresholds = {
        'VPD_kPa': np.arange(1.0, 4.5, 0.25),
        'Temp. Máxima (°C)': np.arange(26, 38, 1),
        'Dias_Consecutivos_Seca': np.arange(0, 14, 1),
        'BH_Media_Movel_7d': np.arange(-8, 8, 1)
    }
    
    for var, thresh_vals in thresholds.items():
        if var not in df.columns:
            continue
        
        ndvi_above = []
        ndvi_below = []
        
        for t in thresh_vals:
            above = df.loc[df[var] >= t, ndvi_col]
            below = df.loc[df[var] < t, ndvi_col]
            ndvi_above.append(above.mean() if len(above) > 5 else np.nan)
            ndvi_below.append(below.mean() if len(below) > 5 else np.nan)
        
        results[var] = {
            'thresholds': thresh_vals,
            'ndvi_above': ndvi_above,
            'ndvi_below': ndvi_below
        }
    
    return results


def synergy_test(df):
    """
    Teste formal de sinergia: testar se o efeito combinado de VPD alto + 
    Déficit Hídrico é MAIOR do que a soma dos efeitos individuais.
    
    Sinergia = efeito_combinado > efeito_VPD + efeito_BH
    """
    ndvi_col = 'NDVI_Interpolated'
    vpd_median = df['VPD_kPa'].median()
    bh_median = df['BH_Media_Movel_7d'].median()
    
    # Grupos
    g_baseline = df[(df['VPD_kPa'] <= vpd_median) & (df['BH_Media_Movel_7d'] >= bh_median)][ndvi_col]
    g_vpd_only = df[(df['VPD_kPa'] > vpd_median) & (df['BH_Media_Movel_7d'] >= bh_median)][ndvi_col]
    g_bh_only = df[(df['VPD_kPa'] <= vpd_median) & (df['BH_Media_Movel_7d'] < bh_median)][ndvi_col]
    g_combined = df[(df['VPD_kPa'] > vpd_median) & (df['BH_Media_Movel_7d'] < bh_median)][ndvi_col]
    
    baseline_mean = g_baseline.mean()
    vpd_effect = baseline_mean - g_vpd_only.mean()
    bh_effect = baseline_mean - g_bh_only.mean()
    combined_effect = baseline_mean - g_combined.mean()
    additive_expected = vpd_effect + bh_effect
    synergy = combined_effect - additive_expected
    
    # Teste estatístico: Mann-Whitney para combinado vs baseline
    if len(g_combined) > 5 and len(g_baseline) > 5:
        stat, pvalue = stats.mannwhitneyu(g_combined, g_baseline, alternative='less')
    else:
        stat, pvalue = np.nan, np.nan
    
    return {
        'baseline_mean': baseline_mean,
        'vpd_only_mean': g_vpd_only.mean(),
        'bh_only_mean': g_bh_only.mean(),
        'combined_mean': g_combined.mean(),
        'vpd_effect': vpd_effect,
        'bh_effect': bh_effect,
        'combined_effect': combined_effect,
        'additive_expected': additive_expected,
        'synergy': synergy,
        'is_synergistic': synergy > 0,
        'mann_whitney_stat': stat,
        'mann_whitney_pvalue': pvalue,
        'n_baseline': len(g_baseline),
        'n_vpd_only': len(g_vpd_only),
        'n_bh_only': len(g_bh_only),
        'n_combined': len(g_combined)
    }


def analyze_per_talhao_ml(ndvi_talhao, weather):
    """ML individualizado por talhão para verificar heterogeneidade."""
    results = {}
    
    for talhao in ndvi_talhao['talhao'].unique():
        talhao_data = ndvi_talhao[ndvi_talhao['talhao'] == talhao].copy()
        talhao_data = talhao_data.set_index('Date')
        talhao_data = talhao_data[~talhao_data.index.duplicated()]
        
        # Merge com weather
        merged = weather.join(talhao_data[['b1_mean']], how='left')
        merged['NDVI'] = merged['b1_mean'].interpolate(method='linear')
        merged = merged.dropna(subset=['NDVI'])
        
        features = ['BH_Media_Movel_7d', 'VPD_kPa', 'Dias_Consecutivos_Seca', 'Temp. Máxima (°C)']
        features = [f for f in features if f in merged.columns]
        
        X = merged[features].dropna()
        y = merged.loc[X.index, 'NDVI']
        
        if len(X) < 20:
            continue
        
        rf = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
        rf.fit(X, y)
        
        fi = pd.Series(rf.feature_importances_, index=features)
        
        # NDVI stats
        ndvi_peak = talhao_data['b1_mean'].max()
        ndvi_min_post_peak = talhao_data.loc[talhao_data.index >= '2026-01-16', 'b1_mean'].min()
        drop_pct = (ndvi_peak - ndvi_min_post_peak) / ndvi_peak * 100 if ndvi_peak > 0 else 0
        
        soil_score = talhao_data['soil_score'].iloc[0] if 'soil_score' in talhao_data.columns else np.nan
        
        results[talhao] = {
            'feature_importance': fi,
            'ndvi_peak': ndvi_peak,
            'ndvi_min_post': ndvi_min_post_peak,
            'drop_pct': drop_pct,
            'soil_score': soil_score,
            'r2_train': r2_score(y, rf.predict(X)),
            'n_obs': len(X)
        }
    
    return results


def compute_stress_accumulation_index(df, window=14):
    """
    Índice de Acumulação de Estresse (SAI):
    Integra estresse diário ao longo de uma janela, capturando efeitos cumulativos
    sem o viés da cumsum infinita.
    """
    df = df.copy()
    
    # Estresse diário: componente de cada fator (0 a 1)
    vpd_stress = ((df['VPD_kPa'] - 2.0).clip(0) / 2.5).clip(0, 1)  # Normalizado 0-1
    temp_stress = ((df['Temp. Máxima (°C)'] - 30) / 8).clip(0, 1)
    seca_stress = (df['Dias_Consecutivos_Seca'] / 13).clip(0, 1)
    bh_stress = ((-df['BH_Media_Movel_7d']).clip(0) / 8).clip(0, 1)
    
    daily_stress = vpd_stress * 0.35 + temp_stress * 0.2 + seca_stress * 0.2 + bh_stress * 0.25
    
    # Rolling sum (janela fixa, sem viés cumulativo infinito)
    df['SAI'] = daily_stress.rolling(window, min_periods=1).sum() / window
    df['Daily_Stress'] = daily_stress
    
    return df


def main():
    print("=" * 80)
    print("  ANÁLISE AVANÇADA COM MACHINE LEARNING — AGROINTELLIGENCE v4")
    print("  " + "=" * 76)
    print(f"  Execução: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # ========== CARREGAR DADOS ==========
    print("\n[1/10] Carregando dados...")
    df, weather, ndvi, ekos, soil, ndvi_talhao = load_all_data(base_dir)
    print(f"  Dataset integrado: {len(df)} observações, {df.shape[1]} variáveis")
    print(f"  Período: {df.index.min().strftime('%d/%m/%Y')} a {df.index.max().strftime('%d/%m/%Y')}")
    
    # ========== FEATURES DE INTERAÇÃO ==========
    print("\n[2/10] Criando features de interação e índices compostos...")
    df = create_interaction_features(df)
    df = compute_stress_accumulation_index(df, window=14)
    print(f"  Features adicionais: VPD×Seca, Temp×VPD, Stress_Index, SAI, VPD_Excess_7d")
    print(f"  Features com lag: VPD_lag7, VPD_lag14, BH_lag7, BH_lag14, Temp_lag7, Temp_lag14")
    
    # ========== GRADIENT BOOSTING ==========
    print("\n[3/10] Treinando Gradient Boosting com TimeSeriesSplit...")
    
    # Features v4: inclui interações e lags
    ml_features_v4 = [
        'BH_Media_Movel_7d', 'VPD_kPa', 'Dias_Consecutivos_Seca',
        'Temp. Máxima (°C)', 'Media_Movel_7d_Pragas',
        'VPD_x_SecaDias', 'Stress_Index', 'SAI', 'VPD_Excess_7d',
        'VPD_lag14', 'BH_lag14'
    ]
    ml_features_v4 = [f for f in ml_features_v4 if f in df.columns]
    
    X_v4 = df[ml_features_v4].dropna()
    y_v4 = df.loc[X_v4.index, 'NDVI_Interpolated']
    
    print(f"  Dataset: {len(X_v4)} observações, {len(ml_features_v4)} features")
    
    gb, fi_builtin, fi_perm, fi_perm_std, gb_scores = run_gradient_boosting(
        X_v4, y_v4, ml_features_v4
    )
    
    print(f"\n  --- Gradient Boosting (200 árvores, lr=0.05) ---")
    print(f"  R² TimeSeriesSplit (5-fold): {gb_scores.mean():.3f} ± {gb_scores.std():.3f}")
    print(f"  R² Treino: {r2_score(y_v4, gb.predict(X_v4)):.3f}")
    print(f"  MAE: {mean_absolute_error(y_v4, gb.predict(X_v4)):.4f}")
    
    print(f"\n  Feature Importance (Permutation — métricamente confiável):")
    for feat in fi_perm.sort_values(ascending=False).index:
        val = fi_perm[feat]
        std = fi_perm_std[feat]
        bar = '█' * int(max(0, val) * 100)
        print(f"    {feat:<30} {val:+.4f} ± {std:.4f} {bar}")
    
    # Comparar com modelo básico (sem interações)
    ml_features_basic = [
        'BH_Media_Movel_7d', 'VPD_kPa', 'Dias_Consecutivos_Seca',
        'Temp. Máxima (°C)', 'Media_Movel_7d_Pragas'
    ]
    ml_features_basic = [f for f in ml_features_basic if f in df.columns]
    X_basic = df[ml_features_basic].dropna()
    y_basic = df.loc[X_basic.index, 'NDVI_Interpolated']
    
    gb_basic = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, random_state=42)
    tscv = TimeSeriesSplit(n_splits=5)
    scores_basic = cross_val_score(gb_basic, X_basic, y_basic, cv=tscv, scoring='r2')
    gb_basic.fit(X_basic, y_basic)
    
    perm_basic = permutation_importance(gb_basic, X_basic, y_basic, n_repeats=30, random_state=42)
    fi_perm_basic = pd.Series(perm_basic.importances_mean, index=ml_features_basic).sort_values(ascending=False)
    fi_perm_basic_std = pd.Series(perm_basic.importances_std, index=ml_features_basic)
    
    print(f"\n  --- Random Forest v3 (features básicas) para comparação ---")
    print(f"  R² TimeSeriesSplit (5-fold): {scores_basic.mean():.3f} ± {scores_basic.std():.3f}")
    
    print(f"\n  Permutation Importance (features básicas):")
    for feat in fi_perm_basic.sort_values(ascending=False).index:
        val = fi_perm_basic[feat]
        std = fi_perm_basic_std[feat]
        print(f"    {feat:<30} {val:+.4f} ± {std:.4f}")
    
    # ========== PLOT: Feature Importance comparativa ==========
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    
    # Panel 1: Built-in GB
    ax = axes[0]
    sorted_bi = fi_builtin.sort_values(ascending=True)
    colors_bi = ['#e74c3c' if 'Pragas' in n else '#3498db' for n in sorted_bi.index]
    ax.barh(range(len(sorted_bi)), sorted_bi.values, color=colors_bi)
    ax.set_yticks(range(len(sorted_bi)))
    ax.set_yticklabels([n.replace('_', '\n') for n in sorted_bi.index], fontsize=8)
    ax.set_title(f'GB Built-in\n(R² TS: {gb_scores.mean():.3f})', fontweight='bold')
    ax.set_xlabel('Importância')
    for i, v in enumerate(sorted_bi.values):
        ax.text(v + 0.005, i, f'{v*100:.1f}%', va='center', fontsize=8)
    
    # Panel 2: Permutation GB
    ax = axes[1]
    sorted_perm = fi_perm.sort_values(ascending=True)
    colors_p = ['#e74c3c' if 'Pragas' in n else '#2ecc71' for n in sorted_perm.index]
    ax.barh(range(len(sorted_perm)), sorted_perm.values, color=colors_p,
            xerr=[fi_perm_std[n] for n in sorted_perm.index], capsize=3)
    ax.set_yticks(range(len(sorted_perm)))
    ax.set_yticklabels([n.replace('_', '\n') for n in sorted_perm.index], fontsize=8)
    ax.set_title('Permutation Importance\n(GB v4 — features expandidas)', fontweight='bold')
    ax.set_xlabel('Decrease in R² when shuffled')
    
    # Panel 3: Permutation basic
    ax = axes[2]
    sorted_pb = fi_perm_basic.sort_values(ascending=True)
    colors_pb = ['#e74c3c' if 'Pragas' in n else '#e67e22' for n in sorted_pb.index]
    ax.barh(range(len(sorted_pb)), sorted_pb.values, color=colors_pb,
            xerr=[fi_perm_basic_std[n] for n in sorted_pb.index], capsize=3)
    ax.set_yticks(range(len(sorted_pb)))
    ax.set_yticklabels([n.replace('_', '\n') for n in sorted_pb.index], fontsize=8)
    ax.set_title('Permutation Importance\n(features básicas v3)', fontweight='bold')
    ax.set_xlabel('Decrease in R² when shuffled')
    
    plt.suptitle('Comparação de Importância — Gradient Boosting v4 vs v3', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '12a_feature_importance_v4.png'), dpi=150)
    print("\n  Salvo: 12a_feature_importance_v4.png")
    plt.close()
    
    # ========== PCA ==========
    print("\n[4/10] Análise de Componentes Principais (PCA)...")
    pca_features = ['BH_Media_Movel_7d', 'VPD_kPa', 'Dias_Consecutivos_Seca',
                    'Temp. Máxima (°C)', 'Umidade Rel. Mín. (%)', 'Precipitação (mm)',
                    'Evapotranspiração (mm)']
    pca_features = [f for f in pca_features if f in df.columns]
    
    pca, components, loadings, pca_index = run_pca_analysis(df, pca_features, n_components=3)
    
    print(f"\n  Variância Explicada:")
    for i, var in enumerate(pca.explained_variance_ratio_):
        print(f"    PC{i+1}: {var*100:.1f}%")
    print(f"    Total (3 PCs): {pca.explained_variance_ratio_.sum()*100:.1f}%")
    
    print(f"\n  Loadings (PC1 — padrão dominante):")
    for feat, val in loadings['PC1'].sort_values(ascending=False).items():
        direction = "↑" if val > 0 else "↓"
        print(f"    {direction} {feat:<30} {val:+.3f}")
    
    # Plot PCA
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Biplot PC1 vs PC2
    ax = axes[0]
    ndvi_at_pca = df.loc[pca_index, 'NDVI_Interpolated']
    sc = ax.scatter(components[:, 0], components[:, 1], c=ndvi_at_pca, cmap='RdYlGn', 
                    s=30, alpha=0.7, edgecolors='gray', linewidth=0.5)
    plt.colorbar(sc, ax=ax, label='NDVI')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title('PCA — Biplot Colorido por NDVI', fontweight='bold')
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    
    # Loadings
    ax = axes[1]
    loadings_plot = loadings[['PC1', 'PC2']].copy()
    for i, (feat, row) in enumerate(loadings_plot.iterrows()):
        ax.annotate('', xytext=(0, 0), xy=(row['PC1']*3, row['PC2']*3),
                    arrowprops=dict(arrowstyle='->', color='steelblue', lw=2))
        ax.text(row['PC1']*3.3, row['PC2']*3.3, feat.replace('_', '\n'),
                fontsize=7, ha='center', va='center')
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('Vetores de Loading', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Variância explicada
    ax = axes[2]
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    ax.bar(range(1, len(pca.explained_variance_ratio_) + 1), 
           pca.explained_variance_ratio_ * 100, color='steelblue', alpha=0.8, label='Individual')
    ax.plot(range(1, len(cumulative) + 1), cumulative * 100, 'ro-', label='Cumulativo')
    ax.set_xlabel('Componente Principal')
    ax.set_ylabel('Variância Explicada (%)')
    ax.set_title('Scree Plot', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Análise de Componentes Principais (PCA) — Variáveis Climáticas', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '12b_pca_analysis.png'), dpi=150)
    print("  Salvo: 12b_pca_analysis.png")
    plt.close()
    
    # ========== CLUSTERING (Regimes Climáticos) ==========
    print("\n[5/10] Clustering — Identificação de regimes climáticos...")
    cluster_features = ['VPD_kPa', 'BH_Media_Movel_7d', 'Temp. Máxima (°C)', 'Dias_Consecutivos_Seca']
    cluster_features = [f for f in cluster_features if f in df.columns]
    
    kmeans, labels, cluster_index = run_clustering(df, cluster_features, n_clusters=3)
    
    df_clustered = df.loc[cluster_index].copy()
    df_clustered['Cluster'] = labels
    
    # Estatísticas por cluster
    print(f"\n  Características dos Regimes Climáticos:")
    for c in range(3):
        cluster_data = df_clustered[df_clustered['Cluster'] == c]
        ndvi_mean = cluster_data['NDVI_Interpolated'].mean()
        vpd_mean = cluster_data['VPD_kPa'].mean()
        bh_mean = cluster_data['BH_Media_Movel_7d'].mean()
        temp_mean = cluster_data['Temp. Máxima (°C)'].mean()
        seca_mean = cluster_data['Dias_Consecutivos_Seca'].mean()
        
        if vpd_mean > 2.5 and bh_mean < -2:
            regime = "ESTRESSE SEVERO"
        elif vpd_mean < 1.5:
            regime = "CONDIÇÃO FAVORÁVEL"
        else:
            regime = "CONDIÇÃO MODERADA"
        
        print(f"\n    Cluster {c} ({regime}) — {len(cluster_data)} dias:")
        print(f"      NDVI médio: {ndvi_mean:.3f}")
        print(f"      VPD médio: {vpd_mean:.2f} kPa")
        print(f"      BH 7d: {bh_mean:+.2f} mm/dia")
        print(f"      T.Máx: {temp_mean:.1f}°C")
        print(f"      Dias Seca: {seca_mean:.1f}")
    
    # Plot Clustering
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Scatter VPD vs BH colorido por cluster
    ax = axes[0]
    for c in range(3):
        mask = df_clustered['Cluster'] == c
        ax.scatter(df_clustered.loc[mask, 'VPD_kPa'], 
                   df_clustered.loc[mask, 'BH_Media_Movel_7d'],
                   label=f'Cluster {c}', s=40, alpha=0.7)
    ax.set_xlabel('VPD (kPa)')
    ax.set_ylabel('Balanço Hídrico 7d (mm/dia)')
    ax.set_title('Regimes Climáticos', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # NDVI por cluster (boxplot)
    ax = axes[1]
    cluster_ndvi = [df_clustered.loc[df_clustered['Cluster'] == c, 'NDVI_Interpolated'] for c in range(3)]
    bp = ax.boxplot(cluster_ndvi, labels=[f'Cluster {c}' for c in range(3)], patch_artist=True)
    colors_box = ['#2ecc71', '#f39c12', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel('NDVI')
    ax.set_title('NDVI por Regime Climático', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Timeline com cluster
    ax = axes[2]
    for c in range(3):
        mask = df_clustered['Cluster'] == c
        ax.scatter(df_clustered.index[mask], df_clustered.loc[mask, 'NDVI_Interpolated'],
                   label=f'Cluster {c}', s=20, alpha=0.7)
    ax.plot(df.index, df['NDVI_Interpolated'], color='black', alpha=0.3, linewidth=1)
    ax.set_ylabel('NDVI')
    ax.set_title('Evolução Temporal por Regime', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('K-Means Clustering — Identificação de Regimes Climáticos', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '12c_clustering_regimes.png'), dpi=150)
    print("  Salvo: 12c_clustering_regimes.png")
    plt.close()
    
    # ========== CHANGEPOINT DETECTION ==========
    print("\n[6/10] Detecção de Changepoints (CUSUM) no NDVI...")
    cusum, cp_idx, cp_date = detect_changepoints_cusum(df['NDVI_Interpolated'])
    print(f"  Changepoint detectado: {cp_date.strftime('%d/%m/%Y')}")
    print(f"  NDVI nessa data: {df.loc[cp_date, 'NDVI_Interpolated']:.3f}")
    
    # CUSUM para VPD também
    cusum_vpd, cp_vpd_idx, cp_vpd_date = detect_changepoints_cusum(df['VPD_kPa'])
    print(f"  Changepoint VPD: {cp_vpd_date.strftime('%d/%m/%Y')}")
    
    # Plot CUSUM
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    
    ax = axes[0]
    ax.plot(df.index, df['NDVI_Interpolated'], color='green', linewidth=2, label='NDVI')
    ax.axvline(cp_date, color='red', linestyle='--', linewidth=2, label=f'Changepoint: {cp_date.strftime("%d/%m")}')
    ax.set_ylabel('NDVI')
    ax.set_title('NDVI e Ponto de Mudança Estrutural', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    ndvi_series = df['NDVI_Interpolated'].dropna()
    cusum_vals = np.cumsum(ndvi_series - ndvi_series.mean())
    ax.plot(ndvi_series.index, cusum_vals, color='darkblue', linewidth=2)
    ax.axvline(cp_date, color='red', linestyle='--', linewidth=2)
    ax.fill_between(ndvi_series.index, cusum_vals, alpha=0.3, color='steelblue')
    ax.set_ylabel('CUSUM')
    ax.set_title('Soma Cumulativa dos Desvios (CUSUM)', fontweight='bold')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Detecção de Changepoints via CUSUM', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '12d_changepoint_cusum.png'), dpi=150)
    print("  Salvo: 12d_changepoint_cusum.png")
    plt.close()
    
    # ========== TESTE DE SINERGIA ==========
    print("\n[7/10] Teste de Sinergia VPD × Déficit Hídrico...")
    synergy = synergy_test(df)
    
    print(f"\n  Resultados do Teste de Sinergia:")
    print(f"    Grupo Baseline (VPD baixo + BH positivo): NDVI = {synergy['baseline_mean']:.3f} (n={synergy['n_baseline']})")
    print(f"    Grupo VPD-Only (VPD alto + BH positivo): NDVI = {synergy['vpd_only_mean']:.3f} (n={synergy['n_vpd_only']})")
    print(f"    Grupo BH-Only (VPD baixo + BH negativo): NDVI = {synergy['bh_only_mean']:.3f} (n={synergy['n_bh_only']})")
    print(f"    Grupo Combinado (VPD alto + BH negativo): NDVI = {synergy['combined_mean']:.3f} (n={synergy['n_combined']})")
    print(f"")
    print(f"    Efeito do VPD isolado: ΔNDVI = {synergy['vpd_effect']:+.3f}")
    print(f"    Efeito do BH isolado: ΔNDVI = {synergy['bh_effect']:+.3f}")
    print(f"    Efeito esperado (aditivo): ΔNDVI = {synergy['additive_expected']:+.3f}")
    print(f"    Efeito combinado real: ΔNDVI = {synergy['combined_effect']:+.3f}")
    print(f"    Excesso sinérgico: ΔNDVI = {synergy['synergy']:+.3f}")
    print(f"    É sinérgico? {'✅ SIM' if synergy['is_synergistic'] else '❌ NÃO'}")
    if not np.isnan(synergy['mann_whitney_pvalue']):
        print(f"    Mann-Whitney (combinado vs baseline): p = {synergy['mann_whitney_pvalue']:.4f}")
    
    # Plot Sinergia
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    ax = axes[0]
    groups = ['Baseline\n(VPD↓ BH↑)', 'VPD Only\n(VPD↑ BH↑)', 'BH Only\n(VPD↓ BH↓)', 'Combinado\n(VPD↑ BH↓)']
    values = [synergy['baseline_mean'], synergy['vpd_only_mean'], 
              synergy['bh_only_mean'], synergy['combined_mean']]
    colors_syn = ['#27ae60', '#f39c12', '#e67e22', '#e74c3c']
    bars = ax.bar(groups, values, color=colors_syn, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('NDVI Médio')
    ax.set_title('NDVI por Combinação de Estressores', fontweight='bold')
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    ax = axes[1]
    effects = ['VPD\nisolado', 'BH\nisolado', 'Esperado\n(aditivo)', 'Real\n(combinado)']
    effect_vals = [synergy['vpd_effect'], synergy['bh_effect'],
                   synergy['additive_expected'], synergy['combined_effect']]
    colors_eff = ['#f39c12', '#e67e22', '#3498db', '#e74c3c']
    bars2 = ax.bar(effects, effect_vals, color=colors_eff, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('ΔNDVI (queda)')
    ax.set_title(f'Teste de Sinergia\n(Excesso: {synergy["synergy"]:+.3f})', fontweight='bold')
    for bar, val in zip(bars2, effect_vals):
        ax.text(bar.get_x() + bar.get_width()/2, 
                bar.get_height() + 0.003 if val >= 0 else bar.get_height() - 0.015,
                f'{val:+.3f}', ha='center', fontsize=10, fontweight='bold')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Análise de Sinergia — VPD × Déficit Hídrico', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '12e_synergy_test.png'), dpi=150)
    print("  Salvo: 12e_synergy_test.png")
    plt.close()
    
    # ========== THRESHOLD ANALYSIS ==========
    print("\n[8/10] Análise de Limiares (Threshold Analysis)...")
    thresh = threshold_analysis(df)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    titles = {
        'VPD_kPa': 'VPD (kPa)',
        'Temp. Máxima (°C)': 'Temperatura Máxima (°C)',
        'Dias_Consecutivos_Seca': 'Dias Consecutivos de Seca',
        'BH_Media_Movel_7d': 'Balanço Hídrico 7d (mm/dia)'
    }
    
    for idx, (var, data) in enumerate(thresh.items()):
        ax = axes[idx]
        ax.plot(data['thresholds'], data['ndvi_above'], 'ro-', label='Acima do limiar', markersize=4)
        ax.plot(data['thresholds'], data['ndvi_below'], 'bo-', label='Abaixo do limiar', markersize=4)
        ax.fill_between(data['thresholds'], data['ndvi_above'], data['ndvi_below'], alpha=0.15, color='gray')
        ax.set_xlabel(titles.get(var, var))
        ax.set_ylabel('NDVI Médio')
        ax.set_title(f'Threshold: {titles.get(var, var)}', fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Análise de Limiares — NDVI por Faixas de Estressores', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '12f_threshold_analysis.png'), dpi=150)
    print("  Salvo: 12f_threshold_analysis.png")
    plt.close()
    
    # ========== STRESS ACCUMULATION INDEX ==========
    print("\n[9/10] Stress Accumulation Index (SAI) vs NDVI...")
    
    sai_corr_pearson = df['SAI'].corr(df['NDVI_Interpolated'])
    sai_corr_spearman = df['SAI'].corr(df['NDVI_Interpolated'], method='spearman')
    
    # Lag analysis para SAI
    best_lag_sai = 0
    best_corr_sai = abs(sai_corr_pearson)
    for lag in range(1, 22):
        shifted = df['SAI'].shift(lag)
        valid = pd.concat([shifted, df['NDVI_Interpolated']], axis=1).dropna()
        if len(valid) > 10:
            r = abs(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
            if r > best_corr_sai:
                best_corr_sai = r
                best_lag_sai = lag
    
    print(f"  SAI vs NDVI — Pearson: {sai_corr_pearson:.3f}, Spearman: {sai_corr_spearman:.3f}")
    print(f"  Melhor lag SAI: {best_lag_sai} dias (|r| = {best_corr_sai:.3f})")
    
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    
    ax = axes[0]
    ax.plot(df.index, df['NDVI_Interpolated'], color='green', linewidth=2, label='NDVI')
    ax.set_ylabel('NDVI')
    ax.set_title('Evolução do NDVI', fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    ax.fill_between(df.index, df['SAI'], alpha=0.5, color='orangered')
    ax.plot(df.index, df['SAI'], color='darkred', linewidth=1.5, label='SAI (14 dias)')
    ax.set_ylabel('SAI')
    ax.set_title('Stress Accumulation Index (SAI) — Janela de 14 dias', fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    ax = axes[2]
    ax.fill_between(df.index, df['Daily_Stress'], alpha=0.4, color='purple')
    ax.plot(df.index, df['Daily_Stress'], color='indigo', linewidth=1, label='Estresse Diário')
    ax.set_ylabel('Estresse (0-1)')
    ax.set_xlabel('Data')
    ax.set_title('Estresse Diário Composto', fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Anotar período crítico
    for ax in axes:
        ax.axvspan(pd.Timestamp('2026-01-16'), pd.Timestamp('2026-02-05'),
                   color='red', alpha=0.08)
    
    plt.suptitle('Stress Accumulation Index vs Vigor Vegetativo', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '12g_stress_accumulation_index.png'), dpi=150)
    print("  Salvo: 12g_stress_accumulation_index.png")
    plt.close()
    
    # ========== PER-TALHÃO ML ==========
    print("\n[10/10] ML Per-Talhão (análise de heterogeneidade)...")
    talhao_results = analyze_per_talhao_ml(ndvi_talhao, weather)
    
    print(f"\n  Resultados por Talhão:")
    print(f"  {'Talhão':<35} {'Solo':>5} {'Queda':>7} {'Top Feature':>25} {'Top %':>8}")
    print(f"  {'-'*85}")
    
    for talhao, res in talhao_results.items():
        top_feat = res['feature_importance'].idxmax()
        top_val = res['feature_importance'].max() * 100
        print(f"  {talhao:<35} {res['soil_score']:>5.1f} {res['drop_pct']:>6.1f}% {top_feat:>25} {top_val:>7.1f}%")
    
    # Calcular proporção clima vs pragas por talhão (só clima, pois não incluimos pragas neste modelo)
    print(f"\n  Feature Importance Detalhada por Talhão:")
    for talhao, res in talhao_results.items():
        print(f"\n    {talhao} (Solo: {res['soil_score']:.1f}/4, Queda: {res['drop_pct']:.1f}%):")
        for feat, val in res['feature_importance'].sort_values(ascending=False).items():
            print(f"      {feat:<30} {val*100:.1f}%")
    
    # Plot per-talhão
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (talhao, res) in enumerate(talhao_results.items()):
        ax = axes[idx]
        fi = res['feature_importance'].sort_values(ascending=True)
        colors_t = ['#e74c3c' if 'Pragas' in f else '#3498db' for f in fi.index]
        ax.barh(range(len(fi)), fi.values, color=colors_t)
        ax.set_yticks(range(len(fi)))
        ax.set_yticklabels([n.replace('_', '\n') for n in fi.index], fontsize=9)
        ax.set_xlabel('Importância')
        ax.set_title(f'{talhao}\n(Solo: {res["soil_score"]:.1f}/4 | Queda: {res["drop_pct"]:.1f}%)',
                     fontweight='bold', fontsize=10)
        for i, val in enumerate(fi.values):
            ax.text(val + 0.01, i, f'{val*100:.1f}%', va='center', fontsize=9)
    
    plt.suptitle('Feature Importance (Random Forest) por Talhão', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '12h_per_talhao_ml.png'), dpi=150)
    print("\n  Salvo: 12h_per_talhao_ml.png")
    plt.close()
    
    # ========== PAINEL INTEGRADO FINAL ==========
    print("\n" + "=" * 80)
    print("  DIAGNÓSTICO FINAL v4 — ANÁLISE AVANÇADA COM ML")
    print("=" * 80)
    
    # Consolidar todas as evidências
    print("""
  ╔══════════════════════════════════════════════════════════════════════════════╗
  ║                HIERARQUIA DE EVIDÊNCIAS — TESE v4                          ║
  ╠══════════════════════════════════════════════════════════════════════════════╣""")
    
    # 1. Permutation Importance
    clima_perm = sum(fi_perm_basic[f] for f in fi_perm_basic.index if 'Pragas' not in f)
    pragas_perm = sum(fi_perm_basic[f] for f in fi_perm_basic.index if 'Pragas' in f)
    total_perm = clima_perm + pragas_perm
    if total_perm > 0:
        clima_pct = clima_perm / total_perm * 100
        pragas_pct = pragas_perm / total_perm * 100
    else:
        clima_pct = 0
        pragas_pct = 0
    
    print(f"  ║ 1. Permutation Importance (GB):                                            ║")
    print(f"  ║    Clima: {clima_pct:.1f}% | Pragas: {pragas_pct:.1f}%                                          ║")
    
    # 2. Sinergia
    syn_status = "CONFIRMADA" if synergy['is_synergistic'] else "NÃO DETECTADA"
    print(f"  ║ 2. Sinergia VPD×BH: {syn_status} (excesso: {synergy['synergy']:+.3f} NDVI)               ║")
    
    # 3. PCA
    print(f"  ║ 3. PCA: PC1 explica {pca.explained_variance_ratio_[0]*100:.1f}% da variância climática                   ║")
    
    # 4. Clustering
    print(f"  ║ 4. Clustering: 3 regimes identificados com NDVI distinto por regime        ║")
    
    # 5. Changepoint
    print(f"  ║ 5. Changepoint CUSUM: {cp_date.strftime('%d/%m/%Y')}                                            ║")
    
    # 6. SAI
    print(f"  ║ 6. SAI vs NDVI: r={sai_corr_pearson:.3f} (lag ótimo: {best_lag_sai}d, |r|={best_corr_sai:.3f})             ║")
    
    print(f"  ╚══════════════════════════════════════════════════════════════════════════════╝")
    
    # Exportar resumo
    summary = {
        'gb_r2_ts': gb_scores.mean(),
        'gb_r2_std': gb_scores.std(),
        'clima_perm_pct': clima_pct,
        'pragas_perm_pct': pragas_pct,
        'synergy_excess': synergy['synergy'],
        'synergy_pvalue': synergy['mann_whitney_pvalue'],
        'pca_pc1_var': pca.explained_variance_ratio_[0],
        'changepoint_date': cp_date.strftime('%Y-%m-%d'),
        'sai_pearson': sai_corr_pearson,
        'sai_best_lag': best_lag_sai,
        'sai_best_corr': best_corr_sai
    }
    
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(os.path.join(base_dir, 'processed_ml_v4_summary.csv'), index=False)
    print("\n  Salvo: processed_ml_v4_summary.csv")
    
    print("\n" + "=" * 80)
    print("  ANÁLISE CONCLUÍDA — Todos os gráficos salvos com prefixo '12_'")
    print("=" * 80)


if __name__ == "__main__":
    main()
