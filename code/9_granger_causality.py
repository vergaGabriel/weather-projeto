"""
9_granger_causality.py
======================
Teste formal de Causalidade de Granger via statsmodels.
Substitui o proxy "Granger-like" do script 6 por p-values reais.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.stattools import grangercausalitytests, adfuller
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


def test_stationarity(series, name):
    """Testa estacionariedade com ADF e retorna resultado."""
    result = adfuller(series.dropna(), autolag='AIC')
    is_stationary = result[1] < 0.05
    return {
        'name': name,
        'ADF_stat': result[0],
        'p_value': result[1],
        'stationary': is_stationary
    }


def run_granger(df, cause_col, effect_col, max_lag=14, cause_label=None):
    """Roda teste de Granger e retorna resultados formatados."""
    label = cause_label or cause_col

    # Montar DataFrame com as duas colunas (efeito primeiro, causa segundo — convenção statsmodels)
    test_df = df[[effect_col, cause_col]].dropna()

    if len(test_df) < max_lag + 10:
        print(f"  ⚠️ {label}: Dados insuficientes ({len(test_df)} obs) para lag máximo {max_lag}")
        max_lag = max(2, len(test_df) // 3)

    try:
        results = grangercausalitytests(test_df, maxlag=max_lag, verbose=False)
    except Exception as e:
        print(f"  ❌ {label}: Erro no teste — {e}")
        return None

    # Extrair p-values do F-test para cada lag
    lag_results = []
    for lag in range(1, max_lag + 1):
        if lag in results:
            f_test = results[lag][0]['ssr_ftest']
            chi2_test = results[lag][0]['ssr_chi2test']
            lag_results.append({
                'Causa': label,
                'Lag': lag,
                'F_stat': f_test[0],
                'F_pvalue': f_test[1],
                'Chi2_stat': chi2_test[0],
                'Chi2_pvalue': chi2_test[1]
            })

    return pd.DataFrame(lag_results)


def main():
    print("=" * 70)
    print("  TESTE FORMAL DE CAUSALIDADE DE GRANGER (Script 9)")
    print("=" * 70)

    if not HAS_STATSMODELS:
        print("\n❌ ERRO: statsmodels não instalado.")
        print("   Instale com: ./venv/bin/pip install statsmodels")
        return

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Carregar dados
    weather = pd.read_csv(os.path.join(base_dir, 'processed_enhanced_weather.csv'),
                          index_col=0, parse_dates=True)
    ndvi = pd.read_csv(os.path.join(base_dir, 'processed_ndvi.csv'),
                       index_col=0, parse_dates=True)
    ekos = pd.read_csv(os.path.join(base_dir, 'processed_ekos_pests.csv'),
                       index_col=0, parse_dates=True)

    df = pd.DataFrame(index=weather.index)
    df = df.join(weather)
    df = df.join(ndvi['b1_mean'], how='left')
    df = df.join(ekos[['Media_Movel_7d_Pragas']], how='left')
    df['Media_Movel_7d_Pragas'] = df['Media_Movel_7d_Pragas'].fillna(0)
    df['NDVI_Interpolated'] = df['b1_mean'].interpolate(method='linear')
    df.dropna(subset=['NDVI_Interpolated'], inplace=True)

    # === Teste de estacionariedade ===
    print("\n--- TESTE DE ESTACIONARIEDADE (ADF) ---")
    test_cols = {
        'NDVI_Interpolated': 'NDVI',
        'BH_Media_Movel_7d': 'Balanço Hídrico 7d',
        'VPD_kPa': 'VPD',
        'Dias_Consecutivos_Seca': 'Dias Seca',
        'Temp. Máxima (°C)': 'T. Máxima',
        'Media_Movel_7d_Pragas': 'Pragas 7d'
    }

    stationarity = {}
    for col, label in test_cols.items():
        if col in df.columns:
            res = test_stationarity(df[col], label)
            stationarity[col] = res
            status = "✅ Estacionária" if res['stationary'] else "❌ Não-estacionária"
            print(f"  {label:<25} ADF={res['ADF_stat']:.3f}, p={res['p_value']:.4f} → {status}")

    # Diferenciar séries não-estacionárias
    df_diff = df.copy()
    diff_applied = []
    for col in test_cols:
        if col in stationarity and not stationarity[col]['stationary']:
            df_diff[col] = df[col].diff()
            diff_applied.append(col)

    if diff_applied:
        print(f"\n  Séries diferenciadas (1ª diferença): {diff_applied}")
    else:
        print(f"\n  Todas as séries já são estacionárias — sem necessidade de diferenciação.")

    # Dropar NaN apenas nas colunas que vamos testar (não em todas)
    granger_cols = list(test_cols.keys())
    df_diff.dropna(subset=granger_cols, inplace=True)
    print(f"  Observações disponíveis após diferenciação: {len(df_diff)}")

    # === Testes de Granger ===
    print("\n" + "=" * 50)
    print("  TESTES DE CAUSALIDADE DE GRANGER")
    print("  H0: X NÃO Granger-causa NDVI")
    print("  Rejeitar H0 (p < 0.05) = evidência de causalidade")
    print("=" * 50)

    cause_features = {
        'BH_Media_Movel_7d': 'Balanço Hídrico 7d',
        'VPD_kPa': 'VPD',
        'Dias_Consecutivos_Seca': 'Dias Seca',
        'Temp. Máxima (°C)': 'T. Máxima',
        'Media_Movel_7d_Pragas': 'Pragas 7d'
    }

    all_results = []
    max_lag = 14

    for col, label in cause_features.items():
        if col not in df_diff.columns:
            continue
        print(f"\n  Testando: {label} → NDVI")
        res = run_granger(df_diff, col, 'NDVI_Interpolated', max_lag=max_lag, cause_label=label)
        if res is not None and len(res) > 0:
            best = res.loc[res['F_pvalue'].idxmin()]
            sig = "✅ SIGNIFICATIVO" if best['F_pvalue'] < 0.05 else "❌ Não significativo"
            print(f"    Melhor lag: {int(best['Lag'])} dias")
            print(f"    F-stat: {best['F_stat']:.3f}, p-value: {best['F_pvalue']:.4f}")
            print(f"    → {sig} (α=0.05)")
            all_results.append(res)

    # Teste reverso (sanidade): NDVI → Clima (não deveria ser significativo)
    print("\n" + "=" * 50)
    print("  TESTE REVERSO (SANIDADE): NDVI → Clima")
    print("=" * 50)
    for col, label in [('BH_Media_Movel_7d', 'Balanço Hídrico 7d'), ('Media_Movel_7d_Pragas', 'Pragas 7d')]:
        if col not in df_diff.columns:
            continue
        print(f"\n  Testando: NDVI → {label}")
        res = run_granger(df_diff, 'NDVI_Interpolated', col, max_lag=max_lag, cause_label=f"NDVI→{label}")
        if res is not None and len(res) > 0:
            best = res.loc[res['F_pvalue'].idxmin()]
            sig = "⚠️ Significativo (bidirecional)" if best['F_pvalue'] < 0.05 else "✅ Não significativo (esperado)"
            print(f"    Melhor lag: {int(best['Lag'])} dias, p={best['F_pvalue']:.4f} → {sig}")

    # === PLOT: Heatmap de p-values ===
    if all_results:
        all_df = pd.concat(all_results, ignore_index=True)

        # Pivotar para heatmap
        pivot = all_df.pivot(index='Causa', columns='Lag', values='F_pvalue')

        fig, ax = plt.subplots(figsize=(14, 5))
        import matplotlib.colors as mcolors

        # Escala: verde = significativo (p<0.05), amarelo = marginal, vermelho = não significativo
        cmap = mcolors.LinearSegmentedColormap.from_list('granger',
               [(0, '#27ae60'), (0.05, '#27ae60'), (0.1, '#f39c12'), (0.5, '#e74c3c'), (1, '#e74c3c')])

        im = ax.imshow(pivot.values, aspect='auto', cmap=cmap, vmin=0, vmax=0.5)

        # Anotar com p-values
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                color = 'white' if val < 0.1 else 'black'
                weight = 'bold' if val < 0.05 else 'normal'
                ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                        color=color, fontsize=9, fontweight=weight)

        ax.set_xticks(range(pivot.shape[1]))
        ax.set_xticklabels([f'{int(c)}d' for c in pivot.columns])
        ax.set_yticks(range(pivot.shape[0]))
        ax.set_yticklabels(pivot.index, fontsize=11)
        ax.set_xlabel('Defasagem (Lag em dias)')
        ax.set_title('Causalidade de Granger: p-values (F-test)\nVerde = Significativo (p<0.05) | Vermelho = Não Significativo',
                      fontsize=13, fontweight='bold')

        plt.colorbar(im, ax=ax, label='p-value', shrink=0.8)
        plt.tight_layout()
        plt.savefig(os.path.join(base_dir, '9_granger_causality.png'), dpi=150)
        print("\nSalvo: 9_granger_causality.png")

    # === Resumo final ===
    print("\n" + "=" * 60)
    print("  RESUMO GRANGER")
    print("=" * 60)
    if all_results:
        all_df = pd.concat(all_results, ignore_index=True)
        for causa in all_df['Causa'].unique():
            subset = all_df[all_df['Causa'] == causa]
            min_p = subset['F_pvalue'].min()
            best_lag = int(subset.loc[subset['F_pvalue'].idxmin(), 'Lag'])
            sig = "SIM ✅" if min_p < 0.05 else ("MARGINAL ⚠️" if min_p < 0.10 else "NÃO ❌")
            print(f"  {causa:<25} → NDVI | melhor p={min_p:.4f} no lag {best_lag}d | Granger-causa: {sig}")


if __name__ == "__main__":
    main()
