import pandas as pd
import matplotlib.pyplot as plt
import os
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

def main():
    print("Iniciando Análise de Deficiências de Solo (Cropman)...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    soil_file = os.path.join(base_dir, "Cropman - Análise de solo", "CSV", "soil_analysis.csv")
    
    if not os.path.exists(soil_file):
        print(f"Erro: Arquivo não encontrado - {soil_file}")
        return
        
    print(f"Carregando: {soil_file}")
    
    df = pd.read_csv(soil_file, sep=";", decimal=",")
    
    # Drop rows that are completely empty
    df.dropna(how='all', inplace=True)
    
    # Agronomic Thresholds
    # pH < 5.0 is critical (acid soil)
    # V% (SATB) < 50% is low fertility
    # P < 15 mg/dm3 is usually low (depends on clay, but let's use 15 as general threshold for crops like soy/corn)
    # Al > 0.5 cmolc/dm3 is toxic to roots
    
    critical_samples = df[
        (df['PHCACL2'] < 5.0) | 
        (df['SATB'] < 50) | 
        (df['P'] < 15) | 
        (df['AL'] > 0.5)
    ].copy()
    
    # Summary
    print("\n--- RESUMO DE SOLO (0-20cm) ---")
    print(f"Total de Amostras: {len(df)}")
    print(f"Amostras com Acidez Crítica (pH < 5.0): {len(df[df['PHCACL2'] < 5.0])}")
    print(f"Amostras com Baixa Fertilidade (V% < 50): {len(df[df['SATB'] < 50])}")
    print(f"Amostras com Baixo Fósforo (P < 15): {len(df[df['P'] < 15])}")
    print(f"Amostras com Alumínio Tóxico (Al > 0.5): {len(df[df['AL'] > 0.5])}")
    
    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. pH distribution
    sns.histplot(df['PHCACL2'], bins=10, ax=axes[0, 0], color='skyblue', kde=True)
    axes[0, 0].axvline(5.0, color='red', linestyle='--', label='Limiar Crítico (5.0)')
    axes[0, 0].set_title('Distribuição de pH (CaCl2)')
    axes[0, 0].legend()
    
    # 2. V% (Base Saturation) Distribution
    sns.histplot(df['SATB'], bins=10, ax=axes[0, 1], color='lightgreen', kde=True)
    axes[0, 1].axvline(50, color='red', linestyle='--', label='V% < 50 (Crítico)')
    axes[0, 1].set_title('Saturação por Bases (V% ou SATB)')
    axes[0, 1].legend()
    
    # 3. P vs pH Scatter
    sns.scatterplot(data=df, x='PHCACL2', y='P', ax=axes[1, 0], size='SATB', hue='SATB', palette='viridis', sizes=(50, 200))
    axes[1, 0].axhline(15, color='red', linestyle='--', label='P Crítico (<15)')
    axes[1, 0].axvline(5.0, color='red', linestyle='--')
    axes[1, 0].set_title('Fósforo (P) x pH')
    axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 4. Al x pH (Aluminum toxicity usually happens in low pH)
    sns.scatterplot(data=df, x='PHCACL2', y='AL', ax=axes[1, 1], color='brown', s=100)
    axes[1, 1].axhline(0.5, color='red', linestyle='--', label='Al Tóxico (>0.5)')
    axes[1, 1].set_title('Alumínio (Al) x pH')
    axes[1, 1].legend()
    
    plt.tight_layout()
    save_path = os.path.join(base_dir, '2_analise_solo_painel.png')
    plt.savefig(save_path)
    print(f"Salvo: 2_analise_solo_painel.png")
    
    # Calculate a simple "Soil Health Score" to use in correlation engine
    # Score 0 to 4 (4 is perfect, 0 is terrible)
    df['Soil_Health_Score'] = 0
    df.loc[df['PHCACL2'] >= 5.0, 'Soil_Health_Score'] += 1
    df.loc[df['SATB'] >= 50, 'Soil_Health_Score'] += 1
    df.loc[df['P'] >= 15, 'Soil_Health_Score'] += 1
    df.loc[df['AL'] <= 0.5, 'Soil_Health_Score'] += 1
    
    df.to_csv(os.path.join(base_dir, 'processed_soil_health.csv'), index=False)

if __name__ == "__main__":
    main()
