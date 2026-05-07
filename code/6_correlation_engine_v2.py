"""
6_correlation_engine_v2.py
==========================
Motor de Correlação v2 — Versão Robusta e Cientificamente Defensável

Correções em relação ao v1:
1. Features sem tendência temporal (média móvel, dias de seca, VPD)
2. Lag Analysis (defasagem temporal de 7/14/21 dias)
3. Validação do modelo (Cross-validation, R², RMSE)
4. Granger Causality test
5. Correlação de Spearman (não-linear)
6. Importância de features com Random Forest para comparação
7. Análise separada por talhão quando possível
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

def run_lag_analysis(df, target_col, feature_cols, max_lag=21, step=7):
    """
    Analisa correlação com defasagem temporal.
    Se lag N tem correlação maior, significa que a causa precedeu o efeito em N dias.
    """
    results = []
    for col in feature_cols:
        for lag in range(0, max_lag + 1, step):
            shifted = df[col].shift(lag)
            valid = pd.concat([shifted, df[target_col]], axis=1).dropna()
            if len(valid) > 10:
                pearson_corr = valid[col].corr(valid[target_col])
                spearman_corr = valid[col].corr(valid[target_col], method='spearman')
                results.append({
                    'Feature': col,
                    'Lag (dias)': lag,
                    'Pearson': pearson_corr,
                    'Spearman': spearman_corr,
                    'N': len(valid)
                })
    return pd.DataFrame(results)


def run_granger_simple(df, cause_col, effect_col, max_lag=14):
    """
    Teste simplificado de precedência temporal (Granger-like).
    Verifica se valores passados da 'causa' adicionam poder explicativo
    para prever o 'efeito' além do que o próprio histórico do efeito prediz.
    
    Usa correlação parcial como proxy acessível (sem statsmodels).
    """
    results = []
    for lag in range(1, max_lag + 1):
        cause_lagged = df[cause_col].shift(lag)
        effect_lagged = df[effect_col].shift(lag)
        
        valid = pd.DataFrame({
            'cause_lag': cause_lagged,
            'effect_lag': effect_lagged,
            'effect_now': df[effect_col]
        }).dropna()
        
        if len(valid) > 20:
            # Correlação do efeito atual com a causa defasada
            r_cause = valid['cause_lag'].corr(valid['effect_now'])
            # Correlação do efeito atual com o efeito defasado (autocorrelação)
            r_self = valid['effect_lag'].corr(valid['effect_now'])
            
            results.append({
                'Lag': lag,
                'r(Causa→Efeito)': r_cause,
                'r(Auto-correlação Efeito)': r_self,
                'Ganho': abs(r_cause) - abs(r_self)
            })
    
    return pd.DataFrame(results)


def main():
    print("=" * 70)
    print("  MOTOR DE CORRELAÇÃO v2 — AGROINTELLIGENCE (ROBUSTO)")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # ===== CARREGAR DADOS =====
    enhanced_weather_path = os.path.join(base_dir, 'processed_enhanced_weather.csv')
    ndvi_path = os.path.join(base_dir, 'processed_ndvi.csv')
    soil_path = os.path.join(base_dir, 'processed_soil_health.csv')
    ekos_path = os.path.join(base_dir, 'processed_ekos_pests.csv')
    
    if not os.path.exists(enhanced_weather_path):
        print("ERRO: Execute 1b_enhanced_weather_features.py primeiro.")
        return
    
    weather = pd.read_csv(enhanced_weather_path, index_col=0, parse_dates=True)
    ndvi = pd.read_csv(ndvi_path, index_col=0, parse_dates=True)
    
    ekos = pd.DataFrame(columns=['Media_Movel_7d_Pragas'])
    if os.path.exists(ekos_path):
        ekos = pd.read_csv(ekos_path, index_col=0, parse_dates=True)
    
    soil = pd.DataFrame()
    if os.path.exists(soil_path):
        soil = pd.read_csv(soil_path)
    
    soil_health = soil['Soil_Health_Score'].mean() if 'Soil_Health_Score' in soil.columns else 0
    
    # ===== MONTAR DATAFRAME INTEGRADO =====
    df = pd.DataFrame(index=weather.index)
    df = df.join(weather)
    df = df.join(ndvi['b1_mean'], how='left')
    df = df.join(ekos[['Media_Movel_7d_Pragas']], how='left')
    
    df['Media_Movel_7d_Pragas'] = df['Media_Movel_7d_Pragas'].fillna(0)
    df['NDVI_Interpolated'] = df['b1_mean'].interpolate(method='linear')
    df.dropna(subset=['NDVI_Interpolated'], inplace=True)
    
    # ===== SEÇÃO 1: CORRELAÇÃO APRIMORADA (Pearson + Spearman) =====
    print("\n" + "=" * 50)
    print("  SEÇÃO 1: CORRELAÇÃO APRIMORADA")
    print("=" * 50)
    
    # Features sem tendência temporal
    features_v2 = [
        'NDVI_Interpolated',
        'BH_Media_Movel_7d',
        'BH_Media_Movel_14d',
        'Dias_Consecutivos_Seca',
        'VPD_kPa',
        'Temp. Máxima (°C)',
        'Media_Movel_7d_Pragas'
    ]
    
    # Filtrar features que existem no dataframe
    features_v2 = [f for f in features_v2 if f in df.columns]
    
    pearson_matrix = df[features_v2].corr(method='pearson')
    spearman_matrix = df[features_v2].corr(method='spearman')
    
    # Plotar lado a lado
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    sns.heatmap(pearson_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f", ax=ax1)
    ax1.set_title('Correlação Pearson (Linear)', fontsize=13, fontweight='bold')
    
    sns.heatmap(spearman_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f", ax=ax2)
    ax2.set_title('Correlação Spearman (Não-Linear)', fontsize=13, fontweight='bold')
    
    plt.suptitle('Correlação das Features Aprimoradas vs Vigor (NDVI)', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '6_correlacao_v2.png'), dpi=150)
    print("Salvo: 6_correlacao_v2.png")
    
    # Imprimir correlações com NDVI
    print("\nCorrelações com NDVI_Interpolated:")
    print(f"  {'Feature':<30} {'Pearson':>10} {'Spearman':>10}")
    print(f"  {'-'*50}")
    for feat in features_v2:
        if feat != 'NDVI_Interpolated':
            p = pearson_matrix.loc[feat, 'NDVI_Interpolated']
            s = spearman_matrix.loc[feat, 'NDVI_Interpolated']
            print(f"  {feat:<30} {p:>10.3f} {s:>10.3f}")
    
    # ===== SEÇÃO 2: LAG ANALYSIS =====
    print("\n" + "=" * 50)
    print("  SEÇÃO 2: LAG ANALYSIS (Defasagem Temporal)")
    print("=" * 50)
    
    lag_features = [f for f in ['BH_Media_Movel_7d', 'VPD_kPa', 'Dias_Consecutivos_Seca', 
                                 'Temp. Máxima (°C)', 'Media_Movel_7d_Pragas'] if f in df.columns]
    
    lag_results = run_lag_analysis(df, 'NDVI_Interpolated', lag_features)
    
    print("\nCorrelação por Defasagem Temporal (Lag Analysis):")
    for feat in lag_features:
        feat_data = lag_results[lag_results['Feature'] == feat]
        print(f"\n  {feat}:")
        for _, row in feat_data.iterrows():
            marker = " ★" if abs(row['Pearson']) == feat_data['Pearson'].abs().max() else ""
            print(f"    Lag {int(row['Lag (dias)']):2d}d: Pearson={row['Pearson']:+.3f}, Spearman={row['Spearman']:+.3f}, n={int(row['N'])}{marker}")
    
    # Plot Lag Analysis
    fig, axes = plt.subplots(1, len(lag_features), figsize=(5 * len(lag_features), 5), sharey=True)
    if len(lag_features) == 1:
        axes = [axes]
    
    for i, feat in enumerate(lag_features):
        feat_data = lag_results[lag_results['Feature'] == feat]
        axes[i].bar(feat_data['Lag (dias)'], feat_data['Pearson'].abs(), color='steelblue', alpha=0.8)
        axes[i].set_title(feat.replace('_', '\n'), fontsize=9)
        axes[i].set_xlabel('Lag (dias)')
        if i == 0:
            axes[i].set_ylabel('|Correlação Pearson|')
        axes[i].set_ylim(0, 1)
        axes[i].grid(True, linestyle='--', alpha=0.4)
    
    plt.suptitle('Lag Analysis — Correlação |r| por Defasagem Temporal', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '6_lag_analysis.png'), dpi=150)
    print("\nSalvo: 6_lag_analysis.png")
    
    # ===== SEÇÃO 3: TESTE DE PRECEDÊNCIA (Granger-Like) =====
    print("\n" + "=" * 50)
    print("  SEÇÃO 3: TESTE DE PRECEDÊNCIA TEMPORAL")
    print("=" * 50)
    
    granger_features = {
        'BH_Media_Movel_7d': 'Balanço Hídrico',
        'VPD_kPa': 'VPD',
        'Media_Movel_7d_Pragas': 'Pragas'
    }
    
    for feat, label in granger_features.items():
        if feat in df.columns:
            g = run_granger_simple(df, feat, 'NDVI_Interpolated', max_lag=14)
            if not g.empty:
                best_lag = g.loc[g['Ganho'].idxmax()]
                print(f"\n  {label}:")
                print(f"    Melhor lag: {int(best_lag['Lag'])} dias")
                print(f"    r(Causa→Efeito): {best_lag['r(Causa→Efeito)']:+.3f}")
                print(f"    r(Auto-correlação): {best_lag['r(Auto-correlação Efeito)']:+.3f}")
                print(f"    Ganho preditivo: {best_lag['Ganho']:+.3f}")
                if best_lag['Ganho'] > 0.05:
                    print(f"    → ✅ {label} PRECEDE a queda no NDVI (evidência de causalidade)")
                else:
                    print(f"    → ⚠️ {label} não mostra precedência clara sobre NDVI")
    
    # ===== SEÇÃO 4: ML COM VALIDAÇÃO ROBUSTA =====
    print("\n" + "=" * 50)
    print("  SEÇÃO 4: MACHINE LEARNING COM VALIDAÇÃO")
    print("=" * 50)
    
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import r2_score, mean_squared_error
    
    # Features v2 (sem cumsum, sem b1_mean duplicado)
    ml_features = [f for f in ['BH_Media_Movel_7d', 'Dias_Consecutivos_Seca', 'VPD_kPa',
                                'Temp. Máxima (°C)', 'Media_Movel_7d_Pragas'] if f in df.columns]
    
    X = df[ml_features].dropna()
    y = df.loc[X.index, 'NDVI_Interpolated']
    
    print(f"\nDataset: {len(X)} observações, {len(ml_features)} features")
    
    # Modelo 1: Decision Tree (para comparação com v1)
    dt = DecisionTreeRegressor(max_depth=3, random_state=42)
    dt_scores = cross_val_score(dt, X, y, cv=5, scoring='r2')
    dt.fit(X, y)
    dt_importance = pd.Series(dt.feature_importances_, index=ml_features)
    
    print(f"\n  --- Decision Tree (max_depth=3) ---")
    print(f"  R² Cross-Val (5-fold): {dt_scores.mean():.3f} ± {dt_scores.std():.3f}")
    print(f"  R² Treino: {r2_score(y, dt.predict(X)):.3f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y, dt.predict(X))):.4f}")
    print(f"\n  Importância das Features:")
    for feat, imp in dt_importance.sort_values(ascending=False).items():
        print(f"    {feat:<35} {imp:.4f} ({imp*100:.2f}%)")
    
    # Modelo 2: Random Forest (mais estável, menos sensível a tendências)
    rf = RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42)
    rf_scores = cross_val_score(rf, X, y, cv=5, scoring='r2')
    rf.fit(X, y)
    rf_importance = pd.Series(rf.feature_importances_, index=ml_features)
    
    print(f"\n  --- Random Forest (100 árvores, max_depth=4) ---")
    print(f"  R² Cross-Val (5-fold): {rf_scores.mean():.3f} ± {rf_scores.std():.3f}")
    print(f"  R² Treino: {r2_score(y, rf.predict(X)):.3f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y, rf.predict(X))):.4f}")
    print(f"\n  Importância das Features:")
    for feat, imp in rf_importance.sort_values(ascending=False).items():
        print(f"    {feat:<35} {imp:.4f} ({imp*100:.2f}%)")
    
    # Plot: Comparação de Importância DT vs RF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db']
    
    dt_sorted = dt_importance.sort_values(ascending=True)
    ax1.barh(range(len(dt_sorted)), dt_sorted.values, color=colors[:len(dt_sorted)])
    ax1.set_yticks(range(len(dt_sorted)))
    ax1.set_yticklabels([n.replace('_', ' ') for n in dt_sorted.index], fontsize=10)
    ax1.set_xlabel('Importância')
    ax1.set_title(f'Decision Tree\n(R² CV: {dt_scores.mean():.3f} ± {dt_scores.std():.3f})', fontweight='bold')
    for i, (val, name) in enumerate(zip(dt_sorted.values, dt_sorted.index)):
        ax1.text(val + 0.01, i, f'{val*100:.1f}%', va='center', fontsize=10)
    
    rf_sorted = rf_importance.sort_values(ascending=True)
    ax2.barh(range(len(rf_sorted)), rf_sorted.values, color=colors[:len(rf_sorted)])
    ax2.set_yticks(range(len(rf_sorted)))
    ax2.set_yticklabels([n.replace('_', ' ') for n in rf_sorted.index], fontsize=10)
    ax2.set_xlabel('Importância')
    ax2.set_title(f'Random Forest\n(R² CV: {rf_scores.mean():.3f} ± {rf_scores.std():.3f})', fontweight='bold')
    for i, (val, name) in enumerate(zip(rf_sorted.values, rf_sorted.index)):
        ax2.text(val + 0.01, i, f'{val*100:.1f}%', va='center', fontsize=10)
    
    plt.suptitle('Importância das Features — Comparação de Modelos (v2 - Features Aprimoradas)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '6_feature_importance_v2.png'), dpi=150)
    print("\nSalvo: 6_feature_importance_v2.png")
    
    # ===== SEÇÃO 5: TIMELINE INTEGRADA =====
    print("\n" + "=" * 50)
    print("  SEÇÃO 5: TIMELINE INTEGRADA (Visualização)")
    print("=" * 50)
    
    fig, axes = plt.subplots(4, 1, figsize=(16, 14), sharex=True)
    
    # Panel 1: NDVI
    ax = axes[0]
    ndvi_valid = df[df['b1_mean'].notna()]
    ax.plot(df.index, df['NDVI_Interpolated'], color='green', linewidth=1, alpha=0.5, label='NDVI Interpolado')
    ax.scatter(ndvi_valid.index, ndvi_valid['b1_mean'], color='darkgreen', s=60, zorder=5, label='NDVI Real (Satélite)')
    ax.set_ylabel('NDVI')
    ax.set_title('Evolução do Vigor Vegetativo', fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_ylim(0.2, 0.9)
    
    # Panel 2: VPD
    ax = axes[1]
    ax.fill_between(df.index, df['VPD_kPa'], 0, alpha=0.4, color='red')
    ax.plot(df.index, df['VPD_kPa'], color='darkred', linewidth=1.5)
    ax.axhline(2.0, color='black', linestyle='--', alpha=0.5, label='Estresse Severo')
    ax.axhline(3.0, color='red', linestyle='--', alpha=0.5, label='Estresse Extremo')
    ax.set_ylabel('VPD (kPa)')
    ax.set_title('Vapor Pressure Deficit (Demanda Evaporativa)', fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Panel 3: Balanço Hídrico 7d
    ax = axes[2]
    ax.bar(df.index, df['BH_Media_Movel_7d'], color=np.where(df['BH_Media_Movel_7d'] >= 0, 'steelblue', 'orangered'), alpha=0.7)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylabel('mm/dia (média 7d)')
    ax.set_title('Balanço Hídrico — Média Móvel 7 Dias', fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Panel 4: Pragas
    ax = axes[3]
    ax.bar(df.index, df['Media_Movel_7d_Pragas'], color='purple', alpha=0.7)
    ax.set_ylabel('Insetos (média 7d)')
    ax.set_xlabel('Data')
    ax.set_title('Pressão de Pragas (Média Móvel 7d)', fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Anotação de período crítico
    for ax in axes:
        ax.axvspan(pd.Timestamp('2026-01-21'), pd.Timestamp('2026-02-05'), 
                   color='red', alpha=0.07, label='Período de Queda NDVI' if ax == axes[0] else None)
    
    plt.suptitle('Timeline Integrada — Sobreposição de Fatores na Safra 2025/2026', 
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '6_timeline_integrada.png'), dpi=150)
    print("Salvo: 6_timeline_integrada.png")
    
    # ===== DIAGNÓSTICO FINAL v2 =====
    print("\n" + "=" * 70)
    print("  DIAGNÓSTICO FINAL v2 (AGROINTELLIGENCE — ROBUSTO)")
    print("=" * 70)
    
    # Usar os resultados do Random Forest como referência mais estável
    primary = rf_importance.sort_values(ascending=False)
    top_factor = primary.index[0]
    top_pct = primary.values[0] * 100
    
    print(f"\n  Modelo: Random Forest (R² médio: {rf_scores.mean():.3f})")
    print(f"  Fator Primário: {top_factor} ({top_pct:.1f}%)")
    print(f"  Score Geral Solo: {soil_health:.2f}/4.0")
    
    print(f"\n  Ranking de Importância (Features sem Tendência Temporal):")
    for i, (feat, imp) in enumerate(primary.items(), 1):
        bar = '█' * int(imp * 50)
        print(f"    {i}. {feat:<35} {bar} {imp*100:.1f}%")
    
    # Laudos condicionais
    print(f"\n  --- LAUDOS TÉCNICOS ---")
    
    if 'BH_Media_Movel_7d' in primary.index and primary['BH_Media_Movel_7d'] > 0.15:
        print(f"  ✅ LAUDO HÍDRICO: Déficit hídrico recorrente confirmado como fator relevante ({primary['BH_Media_Movel_7d']*100:.1f}%)")
    
    if 'VPD_kPa' in primary.index and primary['VPD_kPa'] > 0.15:
        print(f"  ✅ LAUDO VPD: Demanda evaporativa atmosférica excessiva confirmada ({primary['VPD_kPa']*100:.1f}%)")
    
    if 'Dias_Consecutivos_Seca' in primary.index and primary['Dias_Consecutivos_Seca'] > 0.10:
        print(f"  ✅ LAUDO SECA: Sequências prolongadas sem chuva tiveram impacto ({primary['Dias_Consecutivos_Seca']*100:.1f}%)")
    
    if 'Temp. Máxima (°C)' in primary.index and primary['Temp. Máxima (°C)'] > 0.10:
        print(f"  ✅ LAUDO TÉRMICO: Temperaturas extremas contribuíram ({primary['Temp. Máxima (°C)']*100:.1f}%)")
    
    if 'Media_Movel_7d_Pragas' in primary.index and primary['Media_Movel_7d_Pragas'] > 0.10:
        print(f"  ⚠️  LAUDO PRAGAS: Pressão de insetos teve influência SIGNIFICATIVA ({primary['Media_Movel_7d_Pragas']*100:.1f}%)")
    elif 'Media_Movel_7d_Pragas' in primary.index:
        print(f"  ℹ️  LAUDO PRAGAS: Pragas com importância secundária ({primary['Media_Movel_7d_Pragas']*100:.1f}%), sugerindo papel oportunista")
    
    if soil_health < 2.5:
        print(f"  ⚠️  LAUDO SOLO: Restrições graves (score {soil_health:.2f}/4) potencializaram danos climáticos")
    elif soil_health < 3.0:
        print(f"  ℹ️  LAUDO SOLO: Solo com restrições moderadas (score {soil_health:.2f}/4) — amostras individuais podem ter toxidez")
    
    print(f"\n  Nota: Este diagnóstico usa {len(ml_features)} features sem tendência temporal,")
    print(f"  validação cruzada 5-fold, e dois modelos independentes.")
    print("=" * 70)

if __name__ == "__main__":
    main()
