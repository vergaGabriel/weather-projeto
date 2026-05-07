import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import sklearn.preprocessing

def main():
    print("Iniciando Motor de Correlação (AgroIntelligence SaaS)...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    weather_path = os.path.join(base_dir, 'processed_daily_weather.csv')
    ndvi_path = os.path.join(base_dir, 'processed_ndvi.csv')
    soil_path = os.path.join(base_dir, 'processed_soil_health.csv')
    ekos_path = os.path.join(base_dir, 'processed_ekos_pests.csv')
    
    if not (os.path.exists(weather_path) and os.path.exists(ndvi_path)):
        print("Erro: Arquivos processados não encontrados. Rode os passos 1 e 3 primeiro.")
        return
        
    weather = pd.read_csv(weather_path, index_col=0, parse_dates=True)
    ndvi = pd.read_csv(ndvi_path, index_col=0, parse_dates=True)
    
    ekos = pd.DataFrame(columns=['Media_Movel_7d_Pragas'])
    if os.path.exists(ekos_path):
        ekos = pd.read_csv(ekos_path, index_col=0, parse_dates=True)
    
    # Soil is static, just read to check health
    soil_health = 0
    if os.path.exists(soil_path):
        soil = pd.read_csv(soil_path)
        soil_health = soil['Soil_Health_Score'].mean()
        
    print(f"Nota média de Saúde do Solo na fazenda (0 a 4): {soil_health:.2f}")
    if soil_health < 2.5:
        print("ALERTA: Solo apresenta restrições graves que potencializam danos climáticos!")
        
    # Join Weather and NDVI
    # NDVI has less dates, so we can interpolate the weather or just merge as is
    # We will interpolate NDVI to daily to see the continuous effect, then calculate correlations
    
    df = pd.DataFrame(index=weather.index)
    df = df.join(weather)
    df = df.join(ndvi['b1_mean'], how='left')
    df = df.join(ekos[['Media_Movel_7d_Pragas']], how='left')
    
    # Fill NAs for Pests (assume 0 if no record)
    df['Media_Movel_7d_Pragas'] = df['Media_Movel_7d_Pragas'].fillna(0)
    
    # Interpolate NDVI linearly
    df['NDVI_Interpolated'] = df['b1_mean'].interpolate(method='linear')
    
    # Drop NAs
    df.dropna(subset=['NDVI_Interpolated', 'Estresse_Hidrico_Acumulado'], inplace=True)
    
    # Variables to correlate
    features = [
        'NDVI_Interpolated', 
        'Estresse_Hidrico_Acumulado', 
        'Temp. Máxima (°C)', 
        'Precipitação (mm)', 
        'Umidade Rel. Mín. (%)',
        'Media_Movel_7d_Pragas'
    ]
    
    corr_matrix = df[features].corr(method='pearson')
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f")
    plt.title('Correlação Pearson: Preditores vs Vigor (NDVI)')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, '4_matriz_correlacao.png'))
    print("Salvo: 4_matriz_correlacao.png")
    
    # Simple ML regression: Decision tree to find what impacts NDVI the most
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.tree import export_text
    
    X = df[['Estresse_Hidrico_Acumulado', 'Temp. Máxima (°C)', 'Umidade Rel. Mín. (%)', 'Media_Movel_7d_Pragas']]
    y = df['NDVI_Interpolated']
    
    tree = DecisionTreeRegressor(max_depth=3, random_state=42)
    tree.fit(X, y)
    
    importance = pd.Series(tree.feature_importances_, index=X.columns)
    
    print("\n--- DIAGNÓSTICO FINAL (AGROINTELLIGENCE MVP - v2 EKOS Completo) ---")
    print("Importância dos fatores no declínio do NDVI (0 a 1):")
    print(importance.sort_values(ascending=False))
    
    if importance['Estresse_Hidrico_Acumulado'] > 0.3:
        print(">> LAUDO CLIMÁTICO: Falta d'água prolongada (Extremo Estresse Hídrico) é um grande fator responsável pela falha na plantação.")
        
    if importance['Temp. Máxima (°C)'] > 0.3:
        print(">> LAUDO CLIMÁTICO: Queimadura ou escaldadura (Estresse Térmico) afetou bastante.")
        
    if importance['Media_Movel_7d_Pragas'] > 0.2:
        print(">> LAUDO PRAGAS (EKOS): Pressão fortíssima de Insetos (Spodoptera/Helicoverpa/Cigarrinha) derrubou o vigor da planta junto com o clima!")
    
    if soil_health < 2.5:
        print(">> LAUDO SOLO: O Solo não teve capacidade de tamponamento e fornecimento de água/nutrientes.")

if __name__ == "__main__":
    main()
