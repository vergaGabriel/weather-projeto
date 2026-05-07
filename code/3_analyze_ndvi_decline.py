import pandas as pd
import matplotlib.pyplot as plt
import os
import seaborn as sns

def main():
    print("Iniciando Análise de Degradação Vegetativa (OneSoil NDVI)...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ndvi_file = os.path.join(base_dir, "OneSoil - Imagens de Satélite", "CSV", "ndvi_metadata.csv")
    
    if not os.path.exists(ndvi_file):
        print(f"Erro: Arquivo não encontrado - {ndvi_file}")
        return
        
    print(f"Carregando: {ndvi_file}")
    df = pd.read_csv(ndvi_file)
    
    # Filename format: ndvi_raw_<uuid>_YYYY-MM-DD.tiff
    # Extract date using regex or string splitting
    df['Date'] = df['filename'].str.extract(r'_(\d{4}-\d{2}-\d{2})\.tiff')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # We might have multiple geometries/fields. The UUID seems to denote the field.
    # Group by Date and calculate the mean for all fields to see the overall trend
    # Or plot by season_id/field.
    # We will compute the mean globally for simplicity per day.
    
    daily = df.groupby('Date').agg({
        'b1_mean': 'mean',
        'b1_pct_solo': 'mean',
        'b1_pct_veg_baixa': 'mean',
        'b1_pct_veg_mod': 'mean',
        'b1_pct_veg_alta': 'mean',
        'b1_pct_veg_densa': 'mean'
    }).sort_index()

    # Identify when NDVI sharply dropped
    daily['NDVI_Drop'] = daily['b1_mean'].diff()
    
    # Plot 1: Mean NDVI over time
    plt.figure(figsize=(12, 5))
    plt.plot(daily.index, daily['b1_mean'], color='green', marker='o', linestyle='-', linewidth=2)
    plt.title('Evolução do Vigor Vegetativo Médio (NDVI)')
    plt.xlabel('Data')
    plt.ylabel('Média NDVI')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Highlight sharp drops
    significant_drops = daily[daily['NDVI_Drop'] < -0.1]
    if not significant_drops.empty:
        plt.scatter(significant_drops.index, significant_drops['b1_mean'], color='red', s=150, zorder=5, label='Queda Brusca do NDVI')
        plt.legend()
        
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '3_evolucao_ndvi.png'))
    print("Salvo: 3_evolucao_ndvi.png")
    
    # Plot 2: Area Stack of Vegetation Classes
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.stackplot(daily.index, 
                 daily['b1_pct_solo'],
                 daily['b1_pct_veg_baixa'], 
                 daily['b1_pct_veg_mod'], 
                 daily['b1_pct_veg_alta'], 
                 daily['b1_pct_veg_densa'],
                 labels=['Solo Exposto', 'Veg Baixa', 'Veg Moderada', 'Veg Alta', 'Veg Densa'],
                 colors=['#8B4513', '#ffeb3b', '#9acd32', '#4caf50', '#006400'],
                 alpha=0.8)
                 
    ax.set_title('Composição da Cobertura de NDVI ao Longo da Safra')
    ax.set_ylabel('Proporção de Área (%)')
    ax.set_xlabel('Data')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '3_composicao_vegetacao.png'))
    print("Salvo: 3_composicao_vegetacao.png")
    
    # Save the processed data for final correlation
    daily.to_csv(os.path.join(base_dir, 'processed_ndvi.csv'))
    
if __name__ == "__main__":
    main()
