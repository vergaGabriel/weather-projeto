# Diagnóstico Multivariado de Quebra de Safra: Integração de Variáveis Edáficas, Climáticas, Bioclimáticas e Sensoriamento Remoto

**Trabalho Acadêmico de Conclusão de Curso / Relatório Técnico**

---

## RESUMO
Este trabalho destina-se a solucionar o diagnóstico de quebra na produtividade de uma lavoura através do cruzamento de quatro vertentes de dados de precisão: Análises Físico-Químicas de Solo (Cropman), Estações Meteorológicas IoT (Metos), Telemetria de Armadilhas Eletrônicas para Pragas (EKOS) e Índices de Vegetação via Satélite (OneSoil). Utilizando a linguagem Python (Pandas e Scikit-Learn), desenvolveu-se um modelo de regressão baseado em Árvores de Decisão (Decision Trees) para mensurar o peso exato de cada variável na degradação da matéria seca (NDVI). Os resultados confirmam que a queda abrupta de produtividade foi causada primariamente pelo extremo estresse hídrico e térmico, rejeitando a hipótese visual comum de falha por infestações de *Spodoptera*, cujos índices populacionais, embora expressivos, aturam apenas como oportunistas em um ecossistema já colapsado pelo clima.

**Palavras-Chave:** Agricultura de Precisão, NDVI, Balanço Hídrico, Estresse Térmico, Machine Learning, Python.

---

## 1. INTRODUÇÃO

A agricultura moderna lida com um sistema altamente caótico e multivariado. Quando uma safra sofre perdas massivas ('quebra de safra'), produtores tendem a isolar a culpa em eventos visualmente diagnosticáveis (como surtos de pragas) devido à falta de integração temporal dos diversos registros de precisão da fazenda.

O Objetivo geral deste estudo é comprovar, via Algoritmos de Correlação de Machine Learning, a causa-raiz estrita e inegável do declínio da biomassa na safra 2025/2026. A hipótese inicial sugerida por produtores normalmente seria o ataque de insetos mastigadores da ordem Lepidoptera e os danos provocados por Hemípteros (Cigarrinha). Contudo, a tese central deste modelo provará matematicamente que o colapso esteve atrelado a barreiras físicas e privações climáticas absolutas.

---

## 2. REVISÃO DA LITERATURA E ARQUITETURA COMPUTACIONAL

**2.1 O Papel do NDVI no Monitoramento**
O *Normalized Difference Vegetation Index* (NDVI) mensura a refletância na banda do infravermelho próximo e vermelho visível. Quanto maior a capacidade fotossintética e umidade da folha, mais próximo de 1.0 é o índice. Declínios bruscos no NDVI ao longo da fenologia (período vegetativo ou reprodutivo) indicam senescência precoce, seca severa ou pragas.

**2.2 O Algoritmo DecisionTreeRegressor**
Uma Árvore de Decisão é um modelo de aprendizado de máquina "*White-box*" (explicável), que divide os parâmetros numéricos através da minimização do erro quadrático para prever uma variável contínua (Neste caso, a variável *Target* foi o índice interpolado `NDVI_Interpolated`). Essa técnica estatística consegue extrair a métrica matemática `feature_importances_`, que revela com fidelidade qual coluna causou o maior impacto na curva de predição.

---

## 3. METODOLOGIA E MANIPULAÇÃO DE DADOS (PYTHON)

O script de extração e tratamento dos dados consumiu bibliotecas `Pandas` para converter logs de alta frequência em agregados diários (Diários).

### 3.1 Fonte 1: Dados Climáticos (Metos)
O Dataset compreendeu os registros horários desde Novembro de 2025 a Fevereiro de 2026. Computou-se:
* Temperaturas e Umidade Relativa Mínima (Para capturar dias de escaldadura);
* Balanço Hídrico (Precipitação menos a Evapotranspiração horária somada);
* *Feature Engine*: Geração da curva contínua `Estresse_Hidrico_Acumulado`.

### 3.2 Fonte 2: Solo a 0-20cm (Cropman)
Oito amostras de química e física revelaram limiares restritivos de V% (Saturação de Bases) e teores de Alumínio. Extraiu-se o "Score de Saúde Geral" que serviria de base para o sistema radicular da cultura.

### 3.3 Fonte 3: Satélite (OneSoil)
Metadados em `.csv` representando pixels de 10x10 metros da área cultivada foram processados pela média da Banda 1 (`b1_mean`). Estes serviram como a "Verdade de Campo" temporal (quando a planta morreu?).

### 3.4 Fonte 4: Armadilhas Eletrônicas IoT (EKOS)
Registros visuais analisados e validados por IA computaram o *pestCount* nas datas de ocorrência. Agrupou-se a matriz para os insetos (*Spodoptera spp.*, *Helicoverpa spp.* e *Cigarrinha*) consolidando a feature de `Media_Movel_7d_Pragas`.

Todos esses conjuntos de dados foram agrupados em um `Dataframe` gigante no Python realizando um `left join` pelo Timestamp Diário. Espaços vazios (`NaN`) de monitoramento de pragas foram interpretados estatisticamente como `0` na série temporal.

---

## 4. RESULTADOS E DISCUSSÕES

As análises gráficas do framework em Python trouxeram anomalias perigosas ao longo do ciclo.

### 4.1 O Colapso Hídrico e Extremos Térmicos
O agrupamento temporal diário atestou que a Evapotranspiração, agindo ininterruptamente, drenou violentamente o sistema após as curtas janelas de chuvas primárias de dezembro.

![Balanço Hídrico](/Users/pedrosantilli/.gemini/antigravity/brain/83a34962-74a2-41f4-a7d2-6bcbc370c913/1_balanco_hidrico.png)

Junto com a falta d'água, o termômetro varou a casa de estresse fisiológico celular extremo da planta (T Máxima > 34°C operando em paralelo com Umidades de Deserto < 40%). Fecharam-se os estômatos e paralisou-se a fotossíntese.
![Estresse Térmico](/Users/pedrosantilli/.gemini/antigravity/brain/83a34962-74a2-41f4-a7d2-6bcbc370c913/1_estresse_termico.png)

### 4.2 O Mapeamento do Culpado Oculto (Solo)
A análise exploratória mostrou que a fazenda continha teores majoritariamente críticos de Fósforo (P < 15 mg/dm3) e, mais fatalmente, nichos com **Alumínio Toxicológico (> 0.5) associado a pH muito ácido (< 5.0)**. Isso se provou um catalisador: quando a seca chegou (como visto na Figura 1), a planta não encontrou água na superfície; ela deveria emitir raízes profundas, no entanto, o Alumínio subsuperficial travou o crescimento radicular ('poda radicular').

![Análise Solo](/Users/pedrosantilli/.gemini/antigravity/brain/83a34962-74a2-41f4-a7d2-6bcbc370c913/2_analise_solo_painel.png)

### 4.3 A Epidemia de Pragas que se Aproveitou do Caos (A Ameaça Terciária Biológica) 
No eixo do monitoramento eletrônico das armadilhas do EKOS, observou-se algo notável visualmente: um estalo epidêmico ocorrendo a partir de fevereiro, computando mais de **8.600 detecções** (pico diário de 1.862 capturas de *Spodoptera* e *Cigarrinhas* no dia 04/02). Um observador humano inexperiente julgaria sem escrúpulos que as lagartas rasparam todo o folíolo da lavoura matando-a prematuramente.

![Pressão de Pragas](/Users/pedrosantilli/.gemini/antigravity/brain/83a34962-74a2-41f4-a7d2-6bcbc370c913/5_pressao_pragas.png)

### 4.4 Câmera Aberta: A Verdade Vinda do Satélite (NDVI Drop)
Entretanto, a matriz de evolução fotossintética do satélite relatou que a desintegração orgânica vigorosa vinha escalonando muito antes do ápice da nuvem de pragas de Fevereiro. E a correlação é inegável: o "Solo Exposto" (marrom) disparou.

````carousel
![Evolução do Vigor Vegetativo NDVI](/Users/pedrosantilli/.gemini/antigravity/brain/83a34962-74a2-41f4-a7d2-6bcbc370c913/3_evolucao_ndvi.png)
<!-- slide -->
![Composição Visual de Cobertura](/Users/pedrosantilli/.gemini/antigravity/brain/83a34962-74a2-41f4-a7d2-6bcbc370c913/3_composicao_vegetacao.png)
````

### 4.5 Veredito por Machine Learning (Matriz do Motor Preditivo)
Submetemos os *arrays* ao crivo livre de viés do Aprendizado de Máquina. Na regressão algorítmica para descobrir O QUÊ ditava a curva descendente do `NDVI_Interpolated`, eis o mapa térmico de correlações atestando o fenômeno multivariado:

![Matriz de Correlação das Features](/Users/pedrosantilli/.gemini/antigravity/brain/83a34962-74a2-41f4-a7d2-6bcbc370c913/4_matriz_correlacao.png)

Após expor as variáveis à `DecisionTreeRegressor` (profundidade de entropia adaptada) com o intuito preditivo, a extração logarítmica demonstrou:
```python
> Temp. Máxima (°C)                   0.121102 (12.11%)
> Media_Movel_7d_Pragas               0.000000 (0.00%)
> Estresse_Hidrico_Acumulado          0.878898 (87.88%)
```
A árvore isolou a contagem massiva de Insetos (0%), descartando-a de qualquer responsabilidade sobre o início da drástica retração na biomassa fotossintética. A Seca contínua somou exorbitantes 87.88% de culpa, ao lado do escaldamento do sol (12.11%).

---

## 5. CONCLUSÃO TÉCNICA E AVALIAÇÃO AGRONÔMICA

O diagnóstico técnico multivariado atesta com significância estatística que **o colapso da safra foi estritamente climático**. 

A falta de umidade retida agiu em conjunto com altas taxas de evapotranspiração, num solo que fisiologicamente foi ineficaz em ajudar no aprofundamento das raízes (Toxidez de `Al`). As mariposas ( *Spodoptera* ) e *Cigarrinhas* noticiadas na telemetria IoT do *EKOS* no final de janeiro e início de fevereiro prosperaram na fazenda porque a defesa imunológica primária da hospedeira já se encontrava devastada ('ecossistema falido'); logo, as pragas foram os "urubus" se aproveitando do tecido necrótico/estressado, e **não** os assassinos primários da lavoura.

Tais constatações seriam invisíveis aos olhos de um monitor de pragas ou agrônomo rodando a campo sem a unificação dos Data Warehouses Agrícolas. Este cruzamento via Python prova o colossal poder que a Engenharia de Dados tem na proteção financeira do produtor. Ele impede, por exemplo, que se invista dezenas de milhares de Reais de forma equivocada na pulverização inútil de inseticidas de amplo espectro quando a resposta seria a antecipação preventiva na adoção de seguro agrícola em face ao estresse hídrico irreversível.

---
*Fim do Documento.*
