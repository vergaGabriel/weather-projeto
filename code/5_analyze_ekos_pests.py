import pandas as pd
import matplotlib.pyplot as plt
import os
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

def main():
    print("Iniciando Análise de Telemetria de Pragas (EKOS)...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ekos_file = os.path.join(base_dir, "EKOS - Telemetria e Armadilhas Eletrônicas", "CSV", "Pest", "traps_events.csv")
    
    if not os.path.exists(ekos_file):
        print(f"Erro: Arquivo não encontrado - {ekos_file}")
        return
        
    print(f"Carregando: {ekos_file}")
    
    # Read traps events
    df = pd.read_csv(ekos_file, sep=";", decimal=".", low_memory=False)
    
    if 'createdAt' not in df.columns or 'pestCount' not in df.columns:
        print("Erro: Colunas esperadas não encontradas no arquivo.")
        return
    
    # Clean up NaNs
    df.dropna(subset=['createdAt', 'pestCount'], inplace=True)
    
    # Parse date (Format: 2026-02-06T12:29:15.069Z)
    df['Datetime'] = pd.to_datetime(df['createdAt'], format='mixed', errors='coerce', utc=True)
    
    # Some dates might fail if corrupted
    df.dropna(subset=['Datetime'], inplace=True)
    
    # Convert to local datetimes/just date
    df['Date'] = df['Datetime'].dt.tz_localize(None).dt.date
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Daily aggregation of pests
    daily_pests = df.groupby('Date').agg({
        'pestCount': 'sum'
    }).sort_index()

    # Fill date gaps with 0 pests using a continuous date range based on min/max date
    # Actually wait, we should merge this with weather index later
    daily_pests.rename(columns={'pestCount': 'Total_Pragas_Dia'}, inplace=True)
    
    # Plot Traps Events
    plt.figure(figsize=(12, 6))
    plt.plot(daily_pests.index, daily_pests['Total_Pragas_Dia'], marker='o', color='purple', linewidth=2, label="Contagem Diária")
    
    # Smoothing to see the pressure curve
    if len(daily_pests) > 7:
        daily_pests['Media_Movel_7d_Pragas'] = daily_pests['Total_Pragas_Dia'].rolling(window=7, min_periods=1).mean()
        plt.plot(daily_pests.index, daily_pests['Media_Movel_7d_Pragas'], color='orange', linestyle='--', linewidth=3, label="Média Móvel (7d)")
    else:
        daily_pests['Media_Movel_7d_Pragas'] = daily_pests['Total_Pragas_Dia']
        
    plt.title('Pressão de Pragas ao Longo da Safra (Telemetria EKOS)')
    plt.xlabel('Data')
    plt.ylabel('Insetos Capturados / Dia')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '5_pressao_pragas.png'))
    print("Salvo: 5_pressao_pragas.png")
    
    # Summary
    print(f"\n--- RESUMO DE PRAGAS ---")
    print(f"Total de Capturas no período: {int(daily_pests['Total_Pragas_Dia'].sum())}")
    print(f"Pico Máximo Diário: {int(daily_pests['Total_Pragas_Dia'].max())} insetos em {daily_pests['Total_Pragas_Dia'].idxmax().strftime('%Y-%m-%d')}")
    
    # Save the processed data for final correlation
    daily_pests.to_csv(os.path.join(base_dir, 'processed_ekos_pests.csv'))

if __name__ == "__main__":
    main()
