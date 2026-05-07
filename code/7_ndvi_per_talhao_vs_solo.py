"""
7_ndvi_per_talhao_vs_solo.py
============================
Análise de NDVI por Talhão individual cruzado com Score de Saúde do Solo.
Melhoria crítica: ao invés de agregar 4 talhões em média global,
processa cada um separadamente para detectar colapso diferencial.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# MAPEAMENTO CONFIGURÁVEL: season_id → talhão → amostras de solo
# AJUSTE ESTE DICIONÁRIO conforme a realidade de campo!
# ============================================================
TALHAO_CONFIG = {
    '0bf86c8b-2779-4a98-ba25-7cf9518ee316': {
        'name': 'Silagem Convencional (8.9 ha)',
        'soil_samples': [1, 2],
        'label': 'SilConv',
        'color': '#e74c3c'
    },
    '258e47e0-3bdc-4419-bedd-7b85812c2113': {
        'name': 'Grão 4.0 (19.3 ha)',
        'soil_samples': [3, 4],
        'label': 'Grão4',
        'color': '#3498db'
    },
    'b7292cb8-72bb-447a-8feb-8ac983afd50b': {
        'name': 'Grão Convencional (16.6 ha)',
        'soil_samples': [5, 6],
        'label': 'GrãoConv',
        'color': '#2ecc71'
    },
    'f791bf13-1d24-4b4f-88bd-2569162df2b3': {
        'name': 'Silagem 4.0 (8.5 ha)',
        'soil_samples': [7, 8],
        'label': 'Sil4',
        'color': '#9b59b6'
    }
}


def main():
    print("=" * 70)
    print("  ANÁLISE DE NDVI POR TALHÃO × SOLO (Script 7)")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # --- Carregar NDVI raw (por season_id) ---
    ndvi_file = os.path.join(base_dir, "OneSoil - Imagens de Satélite", "CSV", "ndvi_metadata.csv")
    if not os.path.exists(ndvi_file):
        print(f"Erro: {ndvi_file} não encontrado.")
        return

    raw = pd.read_csv(ndvi_file)
    raw['Date'] = raw['filename'].str.extract(r'_(\d{4}-\d{2}-\d{2})\.tiff')
    raw['Date'] = pd.to_datetime(raw['Date'])

    # Filtrar observações válidas (com pixels válidos e b1_mean não-nulo)
    raw_valid = raw[(raw['b1_valid_pixels'] > 0) & (raw['b1_mean'].notna())].copy()

    print(f"Total registros NDVI: {len(raw)}")
    print(f"Registros válidos (sem nuvem): {len(raw_valid)}")

    # --- Carregar Solo ---
    soil_file = os.path.join(base_dir, 'processed_soil_health.csv')
    if not os.path.exists(soil_file):
        print("Erro: processed_soil_health.csv não encontrado. Rode script 2 primeiro.")
        return
    soil = pd.read_csv(soil_file)

    # --- Computar score de solo por talhão ---
    talhao_data = {}
    for sid, cfg in TALHAO_CONFIG.items():
        samples = cfg['soil_samples']
        sample_data = soil[soil['AMOSTRA'].isin(samples)]
        score = sample_data['Soil_Health_Score'].mean() if len(sample_data) > 0 else np.nan

        # NDVI deste talhão
        t_ndvi = raw_valid[raw_valid['season_id'] == sid][['Date', 'b1_mean',
                  'b1_pct_solo', 'b1_pct_veg_baixa', 'b1_pct_veg_mod',
                  'b1_pct_veg_alta', 'b1_pct_veg_densa']].copy()
        t_ndvi = t_ndvi.sort_values('Date').reset_index(drop=True)

        talhao_data[sid] = {
            'config': cfg,
            'soil_score': score,
            'ndvi': t_ndvi,
            'soil_group': 'Bom' if score >= 3.0 else 'Ruim'
        }

        al_values = sample_data['AL'].tolist() if 'AL' in sample_data.columns else []
        ph_values = sample_data['PHCACL2'].tolist() if 'PHCACL2' in sample_data.columns else []

        print(f"\n  Talhão: {cfg['name']}")
        print(f"    Amostras de solo: {samples}")
        print(f"    Score Solo: {score:.1f}/4.0 → Grupo: {talhao_data[sid]['soil_group']}")
        print(f"    pH: {ph_values} | Al: {al_values}")
        print(f"    Observações NDVI válidas: {len(t_ndvi)}")
        if len(t_ndvi) > 0:
            print(f"    NDVI: min={t_ndvi['b1_mean'].min():.3f}, max={t_ndvi['b1_mean'].max():.3f}")

    # === PLOT 7a: NDVI por talhão ===
    fig, ax = plt.subplots(figsize=(14, 7))
    for sid, td in talhao_data.items():
        cfg = td['config']
        ndvi = td['ndvi']
        if len(ndvi) == 0:
            continue
        linestyle = '-' if td['soil_group'] == 'Bom' else '--'
        marker = 'o' if td['soil_group'] == 'Bom' else 's'
        label = f"{cfg['label']} (Solo: {td['soil_score']:.1f}/4 — {td['soil_group']})"
        ax.plot(ndvi['Date'], ndvi['b1_mean'], color=cfg['color'],
                marker=marker, markersize=6, linewidth=2, linestyle=linestyle, label=label)

    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5, label='Limiar NDVI 0.5')
    ax.set_title('Evolução do NDVI por Talhão — Colorido por Qualidade do Solo', fontsize=14, fontweight='bold')
    ax.set_xlabel('Data')
    ax.set_ylabel('NDVI Médio')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_ylim(0.15, 0.95)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '7a_ndvi_por_talhao.png'), dpi=150)
    print("\nSalvo: 7a_ndvi_por_talhao.png")

    # === PLOT 7b: Média dos grupos Bom vs Ruim ===
    # Criar séries temporais agrupadas
    all_dates = sorted(set().union(*[set(td['ndvi']['Date']) for td in talhao_data.values()]))

    bom_vals = []
    ruim_vals = []
    for d in all_dates:
        bom_day = []
        ruim_day = []
        for sid, td in talhao_data.items():
            row = td['ndvi'][td['ndvi']['Date'] == d]
            if len(row) > 0:
                val = row['b1_mean'].values[0]
                if td['soil_group'] == 'Bom':
                    bom_day.append(val)
                else:
                    ruim_day.append(val)
        bom_vals.append(np.mean(bom_day) if bom_day else np.nan)
        ruim_vals.append(np.mean(ruim_day) if ruim_day else np.nan)

    dates_arr = pd.to_datetime(all_dates)
    bom_arr = np.array(bom_vals)
    ruim_arr = np.array(ruim_vals)

    fig, ax = plt.subplots(figsize=(14, 7))
    mask_bom = ~np.isnan(bom_arr)
    mask_ruim = ~np.isnan(ruim_arr)

    ax.plot(dates_arr[mask_bom], bom_arr[mask_bom], color='green', marker='o',
            linewidth=2.5, markersize=7, label='Talhões com Solo BOM (score ≥ 3)')
    ax.plot(dates_arr[mask_ruim], ruim_arr[mask_ruim], color='red', marker='s',
            linewidth=2.5, markersize=7, label='Talhões com Solo RUIM (score < 3)')

    # Destacar período de queda
    ax.axvspan(pd.Timestamp('2026-01-21'), pd.Timestamp('2026-02-05'),
               color='red', alpha=0.08, label='Período de queda NDVI')
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5)

    ax.set_title('NDVI Médio: Talhões com Solo Bom vs Solo Ruim', fontsize=14, fontweight='bold')
    ax.set_xlabel('Data')
    ax.set_ylabel('NDVI Médio do Grupo')
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_ylim(0.15, 0.95)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '7b_ndvi_bom_vs_ruim_solo.png'), dpi=150)
    print("Salvo: 7b_ndvi_bom_vs_ruim_solo.png")

    # === PLOT 7c: Delta (Bom - Ruim) ao longo do tempo ===
    # Só onde ambos têm dados
    both_mask = mask_bom & mask_ruim
    delta = bom_arr[both_mask] - ruim_arr[both_mask]
    delta_dates = dates_arr[both_mask]

    fig, ax = plt.subplots(figsize=(14, 5))
    colors_bar = ['green' if d > 0 else 'red' for d in delta]
    ax.bar(delta_dates, delta, color=colors_bar, alpha=0.7, width=3)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_title('Diferença de NDVI: Solo Bom − Solo Ruim (positivo = solo bom superior)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Data')
    ax.set_ylabel('ΔNDVI')
    ax.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '7c_delta_ndvi_solo.png'), dpi=150)
    print("Salvo: 7c_delta_ndvi_solo.png")

    # === Estatísticas chave ===
    print("\n" + "=" * 60)
    print("  ESTATÍSTICAS POR TALHÃO")
    print("=" * 60)

    results = []
    for sid, td in talhao_data.items():
        cfg = td['config']
        ndvi = td['ndvi']
        if len(ndvi) < 2:
            continue

        # Data do primeiro drop abaixo de 0.5
        below_05 = ndvi[ndvi['b1_mean'] < 0.5]
        first_drop = below_05['Date'].min() if len(below_05) > 0 else 'Nunca'

        # NDVI máximo e data
        peak_idx = ndvi['b1_mean'].idxmax()
        peak_val = ndvi.loc[peak_idx, 'b1_mean']
        peak_date = ndvi.loc[peak_idx, 'Date']

        # NDVI mínimo após o pico
        post_peak = ndvi[ndvi['Date'] >= peak_date]
        min_val = post_peak['b1_mean'].min()
        min_date = post_peak.loc[post_peak['b1_mean'].idxmin(), 'Date']

        # Queda percentual
        drop_pct = ((peak_val - min_val) / peak_val) * 100

        print(f"\n  {cfg['name']} [Solo: {td['soil_score']:.1f}/4]")
        print(f"    Pico NDVI: {peak_val:.3f} em {peak_date.strftime('%d/%m/%Y')}")
        print(f"    Mínimo pós-pico: {min_val:.3f} em {min_date.strftime('%d/%m/%Y')}")
        print(f"    Queda: {drop_pct:.1f}%")
        print(f"    Primeiro registro < 0.5: {first_drop}")

        results.append({
            'season_id': sid,
            'talhao': cfg['name'],
            'label': cfg['label'],
            'soil_score': td['soil_score'],
            'soil_group': td['soil_group'],
            'ndvi_peak': peak_val,
            'peak_date': peak_date,
            'ndvi_min_post_peak': min_val,
            'min_date': min_date,
            'drop_pct': drop_pct
        })

    # Salvar dados por talhão
    all_rows = []
    for sid, td in talhao_data.items():
        ndvi = td['ndvi'].copy()
        ndvi['season_id'] = sid
        ndvi['talhao'] = td['config']['name']
        ndvi['label'] = td['config']['label']
        ndvi['soil_score'] = td['soil_score']
        ndvi['soil_group'] = td['soil_group']
        all_rows.append(ndvi)

    if all_rows:
        df_out = pd.concat(all_rows, ignore_index=True)
        df_out.to_csv(os.path.join(base_dir, 'processed_ndvi_per_talhao.csv'), index=False)
        print("\nSalvo: processed_ndvi_per_talhao.csv")

    # Correlação: soil_score vs queda percentual
    if len(results) >= 3:
        res_df = pd.DataFrame(results)
        corr = res_df['soil_score'].corr(res_df['drop_pct'])
        print(f"\n  Correlação (Score Solo vs % Queda NDVI): {corr:.3f}")
        if corr < -0.3:
            print("  → Talhões com solo pior tiveram quedas MAIORES (evidência de agravamento edáfico)")
        elif corr > 0.3:
            print("  → Talhões com solo melhor tiveram quedas maiores (inesperado — revisar mapeamento)")
        else:
            print("  → Correlação fraca — solo não diferenciou claramente os talhões")


if __name__ == "__main__":
    main()
