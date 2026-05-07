"""
10_ndvi_transparency.py
=======================
Relatório de transparência: quantas observações de NDVI são reais
(satélite sem nuvem) vs interpoladas linearmente.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')


def main():
    print("=" * 70)
    print("  RELATÓRIO DE TRANSPARÊNCIA DO NDVI (Script 10)")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Carregar raw NDVI
    ndvi_file = os.path.join(base_dir, "OneSoil - Imagens de Satélite", "CSV", "ndvi_metadata.csv")
    raw = pd.read_csv(ndvi_file)
    raw['Date'] = raw['filename'].str.extract(r'_(\d{4}-\d{2}-\d{2})\.tiff')
    raw['Date'] = pd.to_datetime(raw['Date'])

    # Carregar weather para saber o range de datas total
    weather = pd.read_csv(os.path.join(base_dir, 'processed_enhanced_weather.csv'),
                          index_col=0, parse_dates=True)
    date_range = pd.date_range(weather.index.min(), weather.index.max(), freq='D')
    total_days = len(date_range)

    season_ids = raw['season_id'].unique()
    print(f"\nPeríodo de análise: {date_range[0].strftime('%d/%m/%Y')} a {date_range[-1].strftime('%d/%m/%Y')} ({total_days} dias)")
    print(f"Talhões (season_ids): {len(season_ids)}")

    # --- Por talhão ---
    talhao_stats = []
    talhao_real_dates = {}

    for sid in season_ids:
        t_data = raw[raw['season_id'] == sid].copy()
        valid = t_data[(t_data['b1_valid_pixels'] > 0) & (t_data['b1_mean'].notna())]
        real_dates = sorted(valid['Date'].unique())
        n_real = len(real_dates)
        ratio = n_real / total_days * 100

        # Gaps
        gaps = []
        for i in range(1, len(real_dates)):
            gap = (real_dates[i] - real_dates[i-1]).days
            gaps.append(gap)
        max_gap = max(gaps) if gaps else 0
        mean_gap = np.mean(gaps) if gaps else 0

        label = sid[:8]
        talhao_stats.append({
            'season_id': sid,
            'label': label,
            'total_images': len(t_data),
            'valid_images': n_real,
            'ratio_pct': ratio,
            'max_gap_days': max_gap,
            'mean_gap_days': mean_gap
        })
        talhao_real_dates[sid] = set(real_dates)

        print(f"\n  Talhão {label}:")
        print(f"    Imagens totais: {len(t_data)}, Válidas: {n_real} ({ratio:.1f}%)")
        print(f"    Gap máximo: {max_gap} dias, Gap médio: {mean_gap:.1f} dias")

    # --- Global (como usado nos scripts atuais) ---
    all_valid_dates = set()
    for dates in talhao_real_dates.values():
        all_valid_dates.update(dates)
    # Filtrar para dentro do range da análise
    all_valid_dates = sorted([d for d in all_valid_dates if d >= date_range[0] and d <= date_range[-1]])
    n_global_real = len(all_valid_dates)
    n_interpolated = total_days - n_global_real

    print(f"\n  --- GLOBAL (agregação atual) ---")
    print(f"  Datas com pelo menos 1 talhão válido: {n_global_real}/{total_days} ({n_global_real/total_days*100:.1f}%)")
    print(f"  Datas 100% interpoladas: {n_interpolated}/{total_days} ({n_interpolated/total_days*100:.1f}%)")

    # === PLOT ===
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), gridspec_kw={'height_ratios': [3, 1]})

    # Panel 1: Timeline por talhão
    ax = axes[0]
    stats_df = pd.DataFrame(talhao_stats)

    for i, sid in enumerate(season_ids):
        label = sid[:8]
        real = talhao_real_dates[sid]
        real_in_range = [d for d in real if d >= date_range[0] and d <= date_range[-1]]

        # Marcar dias reais
        for d in real_in_range:
            ax.scatter(d, i, color='green', s=30, zorder=5)

        # Marcar dias interpolados (no range)
        for d in date_range:
            if d not in real:
                ax.scatter(d, i, color='red', s=5, alpha=0.3, zorder=3)

    ax.set_yticks(range(len(season_ids)))
    ax.set_yticklabels([s[:8] for s in season_ids], fontsize=10)
    ax.set_title('Observações NDVI por Talhão\n🟢 Real (satélite) | 🔴 Sem dado (interpolado)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Data')
    ax.grid(True, linestyle='--', alpha=0.3, axis='x')

    # Panel 2: Ratio por talhão
    ax2 = axes[1]
    colors = ['green' if s['ratio_pct'] > 30 else 'orange' if s['ratio_pct'] > 15 else 'red'
              for s in talhao_stats]
    bars = ax2.barh(range(len(talhao_stats)),
                    [s['ratio_pct'] for s in talhao_stats],
                    color=colors, alpha=0.8)
    ax2.set_yticks(range(len(talhao_stats)))
    ax2.set_yticklabels([s['label'] for s in talhao_stats], fontsize=10)
    ax2.set_xlabel('% de dias com observação real')
    ax2.set_title('Taxa de Observação Real por Talhão', fontweight='bold')
    for i, s in enumerate(talhao_stats):
        ax2.text(s['ratio_pct'] + 1, i, f"{s['ratio_pct']:.1f}% (gap max: {s['max_gap_days']}d)",
                 va='center', fontsize=9)
    ax2.set_xlim(0, 100)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '10_transparencia_ndvi.png'), dpi=150)
    print("\nSalvo: 10_transparencia_ndvi.png")

    # Salvar CSV
    stats_df.to_csv(os.path.join(base_dir, 'processed_ndvi_transparency.csv'), index=False)
    print("Salvo: processed_ndvi_transparency.csv")

    # Caveat
    print("\n" + "=" * 60)
    print("  ⚠️ IMPACTO NA ANÁLISE")
    print("=" * 60)
    print(f"  Os modelos de ML usam NDVI interpolado linearmente.")
    print(f"  Do total de {total_days} dias, {n_interpolated} ({n_interpolated/total_days*100:.0f}%) são sintéticos.")
    print(f"  Gaps de até {max(s['max_gap_days'] for s in talhao_stats)} dias são preenchidos")
    print(f"  com linha reta — padrões de queda/recuperação intermediários são estimados.")
    print(f"  Recomendação: usar apenas pontos reais para correlações críticas.")


if __name__ == "__main__":
    main()
