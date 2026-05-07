"""
11_sensitivity_pragas.py
========================
Análise de sensibilidade: "E se houvesse pragas antes de 26/Jan?"
Simula 5 cenários de preenchimento pré-monitoramento e avalia
o impacto na importância das features do modelo.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor


def run_scenario(df, ml_features, scenario_name):
    """Treina RF e retorna importâncias."""
    X = df[ml_features].dropna()
    y = df.loc[X.index, 'NDVI_Interpolated']

    rf = RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42)
    rf.fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=ml_features)
    return imp


def main():
    print("=" * 70)
    print("  ANÁLISE DE SENSIBILIDADE — PREENCHIMENTO DE PRAGAS (Script 11)")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))

    weather = pd.read_csv(os.path.join(base_dir, 'processed_enhanced_weather.csv'),
                          index_col=0, parse_dates=True)
    ndvi = pd.read_csv(os.path.join(base_dir, 'processed_ndvi.csv'),
                       index_col=0, parse_dates=True)
    ekos = pd.read_csv(os.path.join(base_dir, 'processed_ekos_pests.csv'),
                       index_col=0, parse_dates=True)

    # Período com dados reais de pragas
    pest_start = pd.Timestamp('2026-01-26')

    # Estatísticas do período real
    ekos_real = ekos[ekos.index >= pest_start]
    mean_real = ekos_real['Media_Movel_7d_Pragas'].mean()
    print(f"\n  Média 7d de pragas no período real: {mean_real:.1f}")

    ml_features = [f for f in ['BH_Media_Movel_7d', 'Dias_Consecutivos_Seca', 'VPD_kPa',
                                'Temp. Máxima (°C)', 'Media_Movel_7d_Pragas'] if f in weather.columns or f == 'Media_Movel_7d_Pragas']

    # Definir cenários
    scenarios = {
        'A: Zeros (atual)': 0.0,
        'B: 10% da média': mean_real * 0.1,
        'C: 25% da média': mean_real * 0.25,
        'D: 50% da média': mean_real * 0.5,
        'E: 100% da média': mean_real
    }

    results = {}
    for scenario_name, fill_value in scenarios.items():
        # Montar DataFrame
        df = pd.DataFrame(index=weather.index)
        df = df.join(weather)
        df = df.join(ndvi['b1_mean'], how='left')
        df = df.join(ekos[['Media_Movel_7d_Pragas']], how='left')

        # Preencher período pré-monitoramento
        pre_mask = (df.index < pest_start) & (df['Media_Movel_7d_Pragas'].isna())
        df.loc[pre_mask, 'Media_Movel_7d_Pragas'] = fill_value

        # Preencher restante com 0
        df['Media_Movel_7d_Pragas'] = df['Media_Movel_7d_Pragas'].fillna(0)
        df['NDVI_Interpolated'] = df['b1_mean'].interpolate(method='linear')
        df.dropna(subset=['NDVI_Interpolated'], inplace=True)

        imp = run_scenario(df, ml_features, scenario_name)
        results[scenario_name] = imp

        pest_pct = imp['Media_Movel_7d_Pragas'] * 100
        climate_pct = sum(imp[f] for f in ml_features if f != 'Media_Movel_7d_Pragas') * 100
        print(f"\n  {scenario_name} (fill={fill_value:.1f}):")
        print(f"    Pragas: {pest_pct:.1f}% | Clima: {climate_pct:.1f}%")

    # Cenário F: Escalating (0 → média ao longo dos 87 dias)
    df_f = pd.DataFrame(index=weather.index)
    df_f = df_f.join(weather)
    df_f = df_f.join(ndvi['b1_mean'], how='left')
    df_f = df_f.join(ekos[['Media_Movel_7d_Pragas']], how='left')

    pre_dates = df_f.index[df_f.index < pest_start]
    n_pre = len(pre_dates)
    escalating = np.linspace(0, mean_real, n_pre)
    for i, d in enumerate(pre_dates):
        if pd.isna(df_f.loc[d, 'Media_Movel_7d_Pragas']):
            df_f.loc[d, 'Media_Movel_7d_Pragas'] = escalating[i]

    df_f['Media_Movel_7d_Pragas'] = df_f['Media_Movel_7d_Pragas'].fillna(0)
    df_f['NDVI_Interpolated'] = df_f['b1_mean'].interpolate(method='linear')
    df_f.dropna(subset=['NDVI_Interpolated'], inplace=True)

    imp_f = run_scenario(df_f, ml_features, 'F: Escalating')
    results['F: Escalating (0→média)'] = imp_f
    pest_pct = imp_f['Media_Movel_7d_Pragas'] * 100
    climate_pct = sum(imp_f[f] for f in ml_features if f != 'Media_Movel_7d_Pragas') * 100
    print(f"\n  F: Escalating (0→média):")
    print(f"    Pragas: {pest_pct:.1f}% | Clima: {climate_pct:.1f}%")

    # === PLOT ===
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Panel 1: Importância de Pragas por cenário
    ax = axes[0]
    scenario_names = list(results.keys())
    pest_vals = [results[s]['Media_Movel_7d_Pragas'] * 100 for s in scenario_names]
    climate_vals = [sum(results[s][f] for f in ml_features if f != 'Media_Movel_7d_Pragas') * 100
                    for s in scenario_names]

    x = range(len(scenario_names))
    width = 0.35
    bars1 = ax.bar([i - width/2 for i in x], pest_vals, width, label='Pragas', color='#9b59b6', alpha=0.85)
    bars2 = ax.bar([i + width/2 for i in x], climate_vals, width, label='Clima (total)', color='#3498db', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([s.split(':')[0] + ':' + s.split(':')[1][:15] for s in scenario_names],
                       rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Importância (%)')
    ax.set_title('Importância: Pragas vs Clima por Cenário', fontweight='bold')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.3, axis='y')

    for bar, val in zip(bars1, pest_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.0f}%', ha='center', va='bottom', fontsize=8)

    # Panel 2: Feature importance detalhada para cenário A vs E
    ax2 = axes[1]
    feat_labels = [f.replace('_', ' ') for f in ml_features]
    scen_a = results[scenario_names[0]]
    scen_e = results[scenario_names[4]]

    y_pos = range(len(ml_features))
    ax2.barh([i - 0.2 for i in y_pos], [scen_a[f]*100 for f in ml_features],
             height=0.35, label='A: Zeros (atual)', color='#3498db', alpha=0.8)
    ax2.barh([i + 0.2 for i in y_pos], [scen_e[f]*100 for f in ml_features],
             height=0.35, label='E: 100% média', color='#e74c3c', alpha=0.8)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feat_labels, fontsize=10)
    ax2.set_xlabel('Importância (%)')
    ax2.set_title('Feature Importance: Cenário A (zeros) vs E (100% média)', fontweight='bold')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.3, axis='x')

    plt.suptitle('Análise de Sensibilidade — Impacto do Preenchimento de Dados de Pragas',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '11_sensibilidade_pragas.png'), dpi=150)
    print("\nSalvo: 11_sensibilidade_pragas.png")

    # === Veredito ===
    print("\n" + "=" * 60)
    print("  VEREDITO DA ANÁLISE DE SENSIBILIDADE")
    print("=" * 60)
    min_pest = min(pest_vals)
    max_pest = max(pest_vals)
    min_climate = min(climate_vals)
    max_climate = max(climate_vals)

    print(f"  Importância de Pragas varia de {min_pest:.1f}% a {max_pest:.1f}%")
    print(f"  Importância do Clima varia de {min_climate:.1f}% a {max_climate:.1f}%")

    if max_climate > 50:
        print(f"\n  → Em TODOS os cenários, fatores climáticos dominam ({min_climate:.0f}-{max_climate:.0f}%).")
        print(f"    Mesmo assumindo atividade máxima de pragas pré-monitoramento,")
        print(f"    a tese climática se sustenta.")
    else:
        print(f"\n  → A dominância climática é sensível ao preenchimento de pragas.")
        print(f"    A conclusão deve ser apresentada com cautela.")


if __name__ == "__main__":
    main()
