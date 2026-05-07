"""
1b_enhanced_weather_features.py
===============================
Gera features climáticas aprimoradas para o Motor de Correlação v2.
Resolve a fragilidade da variável cumsum adicionando:
  - Balanço Hídrico Média Móvel (7d e 14d)
  - Dias Consecutivos de Seca
  - VPD (Vapor Pressure Deficit)
  - Indicador binário de estresse extremo
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def calc_vpd(temp_max, rh_min):
    """
    Calcula o Vapor Pressure Deficit (kPa).
    VPD = es - ea
    es = 0.6108 * exp(17.27 * T / (T + 237.3))  (Pressão sat. do vapor a T°C)
    ea = es * (RH / 100)
    """
    es = 0.6108 * np.exp(17.27 * temp_max / (temp_max + 237.3))
    ea = es * (rh_min / 100.0)
    vpd = es - ea
    return vpd

def calc_dias_consecutivos_seca(precip_series, threshold=2.0):
    """
    Calcula dias consecutivos sem chuva significativa (< threshold mm).
    Reseta o contador quando chove acima do threshold.
    """
    is_seco = (precip_series < threshold).astype(int)
    
    # Create groups that break at each rainy day
    groups = (is_seco != is_seco.shift()).cumsum()
    
    # Count cumulative within each group, then mask non-dry days
    dias = is_seco.groupby(groups).cumsum()
    return dias

def main():
    print("Gerando Features Climáticas Aprimoradas...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weather_path = os.path.join(base_dir, 'processed_daily_weather.csv')
    
    if not os.path.exists(weather_path):
        print("Erro: Execute 1_analyze_weather_stress.py primeiro.")
        return
    
    daily = pd.read_csv(weather_path, index_col=0, parse_dates=True)
    
    # ===== FEATURE 1: Balanço Hídrico Média Móvel (sem tendência temporal) =====
    daily['BH_Media_Movel_7d'] = daily['Balanco_Hidrico'].rolling(window=7, min_periods=1).mean()
    daily['BH_Media_Movel_14d'] = daily['Balanco_Hidrico'].rolling(window=14, min_periods=1).mean()
    
    # ===== FEATURE 2: Dias Consecutivos de Seca =====
    daily['Dias_Consecutivos_Seca'] = calc_dias_consecutivos_seca(daily['Precipitação (mm)'])
    
    # ===== FEATURE 3: VPD (Vapor Pressure Deficit) =====
    daily['VPD_kPa'] = calc_vpd(daily['Temp. Máxima (°C)'], daily['Umidade Rel. Mín. (%)'])
    
    # ===== FEATURE 4: Indicador binário de estresse extremo =====
    daily['Estresse_Extremo'] = (
        (daily['Temp. Máxima (°C)'] > 34) & 
        (daily['Umidade Rel. Mín. (%)'] < 40)
    ).astype(int)
    
    # ===== FEATURE 5: Estresse acumulado janelado (7d de extremos) =====
    daily['Estresse_Extremo_7d'] = daily['Estresse_Extremo'].rolling(window=7, min_periods=1).sum()
    
    # ===== Plotar as novas features =====
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    
    # Plot 1: BH Média Móvel vs Cumsum original
    ax1 = axes[0]
    ax1.plot(daily.index, daily['BH_Media_Movel_7d'], color='blue', linewidth=2, label='BH Média Móvel 7d')
    ax1.plot(daily.index, daily['BH_Media_Movel_14d'], color='cyan', linewidth=2, linestyle='--', label='BH Média Móvel 14d')
    ax1.axhline(0, color='red', linestyle=':', alpha=0.5)
    ax1.fill_between(daily.index, daily['BH_Media_Movel_7d'], 0, 
                     where=daily['BH_Media_Movel_7d'] < 0, alpha=0.3, color='red', label='Déficit')
    ax1.fill_between(daily.index, daily['BH_Media_Movel_7d'], 0, 
                     where=daily['BH_Media_Movel_7d'] >= 0, alpha=0.3, color='green', label='Superávit')
    ax1.set_ylabel('mm/dia (média)')
    ax1.set_title('Balanço Hídrico — Média Móvel (sem tendência temporal)')
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle='--', alpha=0.4)
    
    # Plot 2: Dias Consecutivos de Seca
    ax2 = axes[1]
    ax2.bar(daily.index, daily['Dias_Consecutivos_Seca'], color='orange', alpha=0.8)
    ax2.axhline(5, color='red', linestyle='--', label='Limiar Crítico (5 dias)', alpha=0.7)
    ax2.set_ylabel('Dias sem chuva')
    ax2.set_title('Dias Consecutivos de Seca (Precipitação < 2mm)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.4)
    
    # Plot 3: VPD
    ax3 = axes[2]
    ax3.plot(daily.index, daily['VPD_kPa'], color='darkred', linewidth=2)
    ax3.fill_between(daily.index, daily['VPD_kPa'], 0, alpha=0.3, color='red')
    ax3.axhline(2.0, color='black', linestyle='--', label='Estresse Severo (VPD > 2 kPa)', alpha=0.7)
    ax3.axhline(3.0, color='red', linestyle='--', label='Estresse Extremo (VPD > 3 kPa)', alpha=0.7)
    ax3.set_ylabel('VPD (kPa)')
    ax3.set_xlabel('Data')
    ax3.set_title('Vapor Pressure Deficit — Demanda Evaporativa Atmosférica')
    ax3.legend(loc='upper left')
    ax3.grid(True, linestyle='--', alpha=0.4)
    
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '1b_features_aprimoradas.png'), dpi=150)
    print("Salvo: 1b_features_aprimoradas.png")
    
    # Salvar o CSV enhanced
    daily.to_csv(os.path.join(base_dir, 'processed_enhanced_weather.csv'))
    print("Salvo: processed_enhanced_weather.csv")
    
    # Summary
    print("\n--- RESUMO DAS NOVAS FEATURES ---")
    print(f"Máximo de dias consecutivos de seca: {int(daily['Dias_Consecutivos_Seca'].max())}")
    print(f"VPD Médio: {daily['VPD_kPa'].mean():.2f} kPa")
    print(f"VPD Máximo: {daily['VPD_kPa'].max():.2f} kPa (em {daily['VPD_kPa'].idxmax().strftime('%Y-%m-%d')})")
    print(f"Dias com VPD > 2.0 kPa (estresse severo): {(daily['VPD_kPa'] > 2.0).sum()}")
    print(f"Dias com VPD > 3.0 kPa (estresse extremo): {(daily['VPD_kPa'] > 3.0).sum()}")
    print(f"Total dias de estresse extremo (T>34 + UR<40): {daily['Estresse_Extremo'].sum()}")
    
if __name__ == "__main__":
    main()
