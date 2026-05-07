"""
8_ml_pest_window.py
===================
Roda modelos de ML restritos ao subperíodo com dados REAIS de pragas
(26/Jan - 25/Fev 2026) e compara com o modelo full-period.
Remove o viés de 87 dias preenchidos com zero.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score


def bootstrap_importance(X, y, n_bootstrap=100, random_state=42):
    """Calcula feature importance com intervalo de confiança via bootstrap."""
    rng = np.random.RandomState(random_state)
    importances = []
    for i in range(n_bootstrap):
        idx = rng.choice(len(X), size=len(X), replace=True)
        X_boot = X.iloc[idx]
        y_boot = y.iloc[idx]
        rf = RandomForestRegressor(n_estimators=50, max_depth=4, random_state=i)
        rf.fit(X_boot, y_boot)
        importances.append(rf.feature_importances_)
    imp_array = np.array(importances)
    return imp_array.mean(axis=0), imp_array.std(axis=0)


def run_model(X, y, label, n_cv=5):
    """Roda DT e RF, retorna importâncias."""
    if len(X) < 10:
        print(f"  ⚠️ {label}: Apenas {len(X)} obs — amostra insuficiente para ML confiável")

    # Adaptar CV ao tamanho da amostra
    actual_cv = min(n_cv, max(2, len(X) // 5))

    dt = DecisionTreeRegressor(max_depth=3, random_state=42)
    dt.fit(X, y)
    dt_imp = pd.Series(dt.feature_importances_, index=X.columns)

    rf = RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42)
    rf_scores = cross_val_score(rf, X, y, cv=actual_cv, scoring='r2')
    rf.fit(X, y)
    rf_imp = pd.Series(rf.feature_importances_, index=X.columns)

    # Bootstrap para intervalo de confiança
    boot_mean, boot_std = bootstrap_importance(X, y)
    boot_imp = pd.Series(boot_mean, index=X.columns)
    boot_err = pd.Series(boot_std, index=X.columns)

    print(f"\n  --- {label} ---")
    print(f"  Observações: {len(X)}, CV folds: {actual_cv}")
    print(f"  R² CV (RF): {rf_scores.mean():.3f} ± {rf_scores.std():.3f}")
    print(f"  R² Treino (RF): {r2_score(y, rf.predict(X)):.3f}")
    print(f"\n  Feature Importance (Random Forest ± Bootstrap IC):")
    for feat in rf_imp.sort_values(ascending=False).index:
        print(f"    {feat:<35} {rf_imp[feat]*100:5.1f}% ± {boot_err[feat]*100:.1f}%")

    return {
        'dt_imp': dt_imp,
        'rf_imp': rf_imp,
        'boot_imp': boot_imp,
        'boot_err': boot_err,
        'rf_r2_cv': rf_scores.mean(),
        'rf_r2_std': rf_scores.std(),
        'n_obs': len(X),
        'n_cv': actual_cv
    }


def main():
    print("=" * 70)
    print("  ML RESTRITO AO PERÍODO COM DADOS REAIS DE PRAGAS (Script 8)")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))

    weather = pd.read_csv(os.path.join(base_dir, 'processed_enhanced_weather.csv'),
                          index_col=0, parse_dates=True)
    ndvi = pd.read_csv(os.path.join(base_dir, 'processed_ndvi.csv'),
                       index_col=0, parse_dates=True)
    ekos = pd.read_csv(os.path.join(base_dir, 'processed_ekos_pests.csv'),
                       index_col=0, parse_dates=True)

    # Montar DataFrame integrado
    df = pd.DataFrame(index=weather.index)
    df = df.join(weather)
    df = df.join(ndvi['b1_mean'], how='left')
    df = df.join(ekos[['Media_Movel_7d_Pragas']], how='left')
    df['Media_Movel_7d_Pragas'] = df['Media_Movel_7d_Pragas'].fillna(0)
    df['NDVI_Interpolated'] = df['b1_mean'].interpolate(method='linear')
    df.dropna(subset=['NDVI_Interpolated'], inplace=True)

    ml_features = [f for f in ['BH_Media_Movel_7d', 'Dias_Consecutivos_Seca', 'VPD_kPa',
                                'Temp. Máxima (°C)', 'Media_Movel_7d_Pragas'] if f in df.columns]

    # --- Modelo FULL PERIOD ---
    X_full = df[ml_features].dropna()
    y_full = df.loc[X_full.index, 'NDVI_Interpolated']
    print("\n" + "=" * 50)
    print("  PERÍODO COMPLETO (Nov 2025 - Fev 2026)")
    full_results = run_model(X_full, y_full, "Período Completo")

    # --- Modelo PEST WINDOW ---
    pest_start = pd.Timestamp('2026-01-26')
    pest_end = pd.Timestamp('2026-02-25')
    df_pest = df.loc[pest_start:pest_end].copy()

    X_pest = df_pest[ml_features].dropna()
    y_pest = df_pest.loc[X_pest.index, 'NDVI_Interpolated']
    print("\n" + "=" * 50)
    print("  JANELA COM PRAGAS REAIS (26/Jan - 25/Fev)")
    pest_results = run_model(X_pest, y_pest, "Janela de Pragas (31 dias)")

    # === PLOT: Comparação lado a lado ===
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db']

    for ax, results, title in [
        (axes[0], full_results, f"Período Completo\n(n={full_results['n_obs']}, R² CV: {full_results['rf_r2_cv']:.3f})"),
        (axes[1], pest_results, f"Janela Pragas Reais (31d)\n(n={pest_results['n_obs']}, R² CV: {pest_results['rf_r2_cv']:.3f})")
    ]:
        imp = results['rf_imp'].sort_values(ascending=True)
        err = results['boot_err'][imp.index]
        y_pos = range(len(imp))

        bars = ax.barh(y_pos, imp.values, color=colors[:len(imp)], alpha=0.85)
        ax.errorbar(imp.values, y_pos, xerr=err.values, fmt='none', ecolor='black', capsize=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([n.replace('_', ' ') for n in imp.index], fontsize=10)
        ax.set_xlabel('Importância (Random Forest)')
        ax.set_title(title, fontweight='bold', fontsize=11)
        for i, (val, name) in enumerate(zip(imp.values, imp.index)):
            ax.text(val + 0.02, i, f'{val*100:.1f}%', va='center', fontsize=10)

    plt.suptitle('Comparação: Feature Importance — Período Completo vs Janela com Pragas Reais',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '8_feature_importance_comparison.png'), dpi=150)
    print("\nSalvo: 8_feature_importance_comparison.png")

    # --- Resumo comparativo ---
    print("\n" + "=" * 60)
    print("  RESUMO COMPARATIVO")
    print("=" * 60)
    pest_feat = 'Media_Movel_7d_Pragas'
    if pest_feat in full_results['rf_imp'].index:
        full_pest = full_results['rf_imp'][pest_feat] * 100
        window_pest = pest_results['rf_imp'][pest_feat] * 100
        diff = window_pest - full_pest
        print(f"\n  Importância de Pragas:")
        print(f"    Período Completo (87 dias com zeros): {full_pest:.1f}%")
        print(f"    Janela Real (31 dias):                {window_pest:.1f}%")
        print(f"    Diferença:                            {diff:+.1f}%")
        if diff > 5:
            print(f"  → ⚠️ A importância de pragas AUMENTOU {diff:.0f}pp quando usando dados reais.")
            print(f"    O modelo full-period SUBESTIMA o papel das pragas.")
        elif diff < -5:
            print(f"  → Pragas perderam importância mesmo com dados reais — papel genuinamente secundário.")
        else:
            print(f"  → Importância similar em ambos os períodos.")

    # Clima agrupado
    climate_feats = [f for f in ml_features if f != pest_feat]
    full_climate = sum(full_results['rf_imp'][f] for f in climate_feats) * 100
    window_climate = sum(pest_results['rf_imp'][f] for f in climate_feats) * 100
    print(f"\n  Fatores Climáticos combinados:")
    print(f"    Período Completo: {full_climate:.1f}%")
    print(f"    Janela Real:      {window_climate:.1f}%")


if __name__ == "__main__":
    main()
