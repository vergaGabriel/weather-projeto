import pandas as pd
import matplotlib.pyplot as plt
import os
import seaborn as sns

def main():
    print("Iniciando Análise de Estresse Climático (Metos)...")
    
    # Path to the data
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weather_file = os.path.join(base_dir, "Metos - Estação Meteorológica", "CSV", "Relatório Horário de 01-11-2025 - 25-02-2026 - GMT - 03h00.csv")
    
    if not os.path.exists(weather_file):
        print(f"Erro: Arquivo não encontrado - {weather_file}")
        return
        
    print(f"Carregando: {weather_file}")
    # Load dataset
    df = pd.read_csv(weather_file, sep=";", decimal=",", na_values=[""])
    
    # Cleaning 'Data' column to extract pure datetime
    # Format: "01/11/2025 - 00:00 / GMT - 03:00"
    df['Datetime'] = df['Data'].str.split(' /').str[0]
    df['Datetime'] = pd.to_datetime(df['Datetime'], format="%d/%m/%Y - %H:%M")
    
    df.set_index('Datetime', inplace=True)
    df.sort_index(inplace=True)
    
    # Basic data aggregation daily
    # Numeric columns
    numeric_cols = [
        col for col in df.columns 
        if col not in ['Data', 'Estação', 'Latitude', 'Longitude']
    ]
    
    # Fill NA Evapotranspiracao with 0 just for summation but we should be careful. 
    # Actually some days might not have it recorded if raining a lot, but usually it's continuous.
    df['Evapotranspiração (mm)'] = df['Evapotranspiração (mm)'].fillna(0)
    
    daily = df.resample('D').agg({
        'Temp. Máxima (°C)': 'max',
        'Temp. Mínima (°C)': 'min',
        'Temp. Média (°C)': 'mean',
        'Precipitação (mm)': 'sum',
        'Evapotranspiração (mm)': 'sum',
        'Umidade Rel. Mín. (%)': 'min',
        'Umidade Rel. Máxima (%)': 'max'
    })
    
    daily['Balanco_Hidrico'] = daily['Precipitação (mm)'] - daily['Evapotranspiração (mm)']
    daily['Estresse_Hidrico_Acumulado'] = daily['Balanco_Hidrico'].cumsum()
    
    # Plot 1: Water Balance
    plt.figure(figsize=(12, 6))
    plt.plot(daily.index, daily['Estresse_Hidrico_Acumulado'], label='Balanço Hídrico Acumulado (P-E)', color='purple', linewidth=2)
    plt.bar(daily.index, daily['Precipitação (mm)'], label='Precipitação (mm)', color='blue', alpha=0.5)
    plt.bar(daily.index, -daily['Evapotranspiração (mm)'], label='Evapotranspiração (mm)', color='orange', alpha=0.5)
    plt.title('Balanço Hídrico Diário e Acumulado na Safra')
    plt.xlabel('Data')
    plt.ylabel('mm / Acumulado (mm)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '1_balanco_hidrico.png'))
    print("Salvo: 1_balanco_hidrico.png")
    
    # Plot 2: Thermal and Dry Stress
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    color = 'tab:red'
    ax1.set_xlabel('Data')
    ax1.set_ylabel('Temperatura Máxima (°C)', color=color)
    ax1.plot(daily.index, daily['Temp. Máxima (°C)'], color=color, label='T Máxima')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()  
    color = 'tab:brown'
    ax2.set_ylabel('Umidade Rel. Minima (%)', color=color)  
    ax2.plot(daily.index, daily['Umidade Rel. Mín. (%)'], color=color, linestyle='--', label='UR Mínima')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Highlight days with TMax > 34 and UR Min < 40 (Extreme Stress)
    stress_days = daily[(daily['Temp. Máxima (°C)'] > 34) & (daily['Umidade Rel. Mín. (%)'] < 40)]
    if not stress_days.empty:
        ax1.scatter(stress_days.index, stress_days['Temp. Máxima (°C)'], color='black', s=100, zorder=5, label='Alerta de Seca Extrema')
    
    fig.tight_layout()  
    plt.title('Identificação de Estresse Térmico e Hídrico Acentuado')
    fig.legend(loc="upper left")
    plt.savefig(os.path.join(base_dir, '1_estresse_termico.png'))
    print("Salvo: 1_estresse_termico.png")
    
    print("\n--- RESUMO DE CLIMA ---")
    print(f"Precipitação Total Período: {daily['Precipitação (mm)'].sum():.2f} mm")
    print(f"Evapotranspiração Total Estimada: {daily['Evapotranspiração (mm)'].sum():.2f} mm")
    print(f"Balanço Hídrico Acumulado: {daily['Estresse_Hidrico_Acumulado'].iloc[-1]:.2f} mm")
    print(f"Dias de Risco (T > 34 e UR < 40): {len(stress_days)}")
    if not stress_days.empty:
        print("Datas de Risco:", [d.strftime('%Y-%m-%d') for d in stress_days.index])
    
    # Save the processed summary for the correlation engine later
    daily.to_csv(os.path.join(base_dir, "processed_daily_weather.csv"))

if __name__ == "__main__":
    main()
