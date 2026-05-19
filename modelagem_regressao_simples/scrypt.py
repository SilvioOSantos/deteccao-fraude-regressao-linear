# -*- coding: utf-8 -*-
"""
Created on Mon Apr 13 10:50:53 2026

@author: silva
"""
# In[0.1]: Instalação dos pacotes

# pip install pandas
# pip install numpy
# pip install seaborn
# pip install matplotlib
# pip install plotly
# pip install scipy
# pip install statsmodels
# pip install scikit-learn


# In[0.2]: Importação dos pacotes

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm

# In[0.3]: Carregando o dataframe

df_fraude_ecommerce = pd.read_csv('base_fraude_sintetica.csv', delimiter=',')


# Caracteristicas das variaveis

df_fraude_ecommerce.info()

df_fraude_ecommerce.describe()

# In[0.4]: gráfico de dispersão com ajuste linear

plt.figure(figsize=(15, 10))

sns.regplot(
    data=df_fraude_ecommerce, 
    x='tempo_conta_dias', 
    y='valor_transacao', 
    marker='o', 
    ci=False,
    scatter_kws={"color": 'navy', 'alpha': 0.6, 's': 100, 'label': 'Valores Reais'},
    line_kws={"color": 'grey', 'linewidth': 5, 'label': 'Fitted Values (Reta Regressão)'}
)

plt.title('Valores Reais e Fitted Values (Modelo de Regressão)', fontsize=30)
plt.xlabel('Tempo de Conta (Dias)', fontsize=24)
plt.ylabel('Valor Transação (R$)', fontsize=24)

plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

plt.xlim(0, 365) 
plt.ylim(0, 1500) 

plt.legend(fontsize=20, loc='upper right')
plt.grid(True, linestyle='--', alpha=0.5) 
plt.show()

# In[0.5] Interpretação do grafico

# A gráfico apresenta correlação inversa, a reta desecendente confirma a nossa premissa: contas mais
# novas (perto do zero no eixo X) apresentam tentativas de fraude com valores significativamente mais
# altos.

# In[0.6] Estimação do modelo de regressão linear simples

modelo = sm.OLS.from_formula('valor_transacao ~ tempo_conta_dias', df_fraude_ecommerce).fit()

modelo.summary()

# In[0.7] Interpretação do modelo


# Equação do modelo:

# Valor_transação = 1224,62 - 2,56.tempo_conta_dias


# Teoricamente, uma conta aberta hoje (0 dias) teria uma expectativa de transação em torno de
# R$ 1224,62.


# Tempo de conta em dias: Apresenta correlação negativa, para cada dia adicional de antiguidade
# da conta, o valor da transação tende a diminuir cerca de 2,56 unidades monetárias.

# Para cenários de fraude, é comum observar que contas novas tentam transacionar valores muito
# altos antes de serem detectadas. O modelo capturou essa tendência.

# In[0.8] Salvando os Fitted values (variavel yhat) e residuals (variavel erro) no dataset

df_fraude_ecommerce['yhat'] = modelo.fittedvalues
df_fraude_ecommerce['erro'] = modelo.resid
df_fraude_ecommerce

# In[0.9] gráfico de regressão e dispersão, Homocedasticidade e normalidade

# 1. Configurando o estilo visual
sns.set_theme(style="whitegrid")
plt.figure(figsize=(16, 5))

# --- GRÁFICO 1: Regressão e Dispersão ---
plt.subplot(1, 3, 1)
sns.regplot(x='tempo_conta_dias', y='valor_transacao', data=df_fraude_ecommerce, 
            line_kws={"color": "red"}, scatter_kws={'alpha':0.3})
plt.title('Regressão: Tempo de Conta vs Valor')
plt.xlabel('Tempo de Conta (Dias)')
plt.ylabel('Valor da Transação')

# --- GRÁFICO 2: Homocedasticidade (Resíduos vs Preditos) ---
phat = modelo.predict()
residuos = modelo.resid
plt.subplot(1, 3, 2)
sns.scatterplot(x=modelo.predict(), y=modelo.resid)
plt.axhline(y=0, color='black', linestyle='--')
plt.title('Análise de Resíduos (Homocedasticidade)')
plt.xlabel('Valores Preditos (phat)')
plt.ylabel('Resíduos (Erros)')

# --- GRÁFICO 3: Distribuição dos Erros (Normalidade) ---
plt.subplot(1, 3, 3)
sns.histplot(modelo.resid, kde=True, color='purple')
plt.title('Distribuição dos Resíduos')
plt.xlabel('Erro')

plt.tight_layout()
plt.show()

# In[0.10] Interpretação dos gráficos

# O gráfico de regressão apresenta uma clara tendência linear negativa. Conforme o tempo de conta
# aumenta, o valor da transação médio diminui. A maior dispersão( e os valores mais altos) ocorre
# nos primeiros 50 a 100 dias. Isso valida a hipótese de que contas novas são o principal vetor
# de transações de alto valor. O que é um indicador clássico de risco no e-commerce.


# A análise de resíduos(Homocedasticidade) mostra os pontos distribuídos de forma homogênea acima e
# abaixo da linha tracejada (zero). Não há um formato de funil.

# A distribuição dos resíduos mostra um histograma que segue quase perfeitamente a linha
# da distribuição normal. Como os erros são normais, as inferências estatísticas são validas.
# O modelo não está enviesado, ele erra  para mais e para menos na mesma proporção e intensidade.

# In[0.11] Identificação dos Outliers

# Foi utilizado o conceito de resíduos padronizados. Na estatística, quando um erro está a mais de 2
# ou 3 desvios padrão de distância da média( que é zero), ele é considerado um outlier. No contexto de
# fraude, um resíduo positivo alto significa que o modelo esperava um valor baixo pela idade da conta,
# mas o valor real foi muito alto o que é um alerta a ser analisado.

# 1. Calculando os resíduos padronizados
# (Resíduo - Média) / Desvio Padrão
std_resid = modelo.resid / np.sqrt(modelo.mse_resid)

# 2. Adicionando ao DataFrame original para análise
df_fraude_ecommerce['residuos_padronizados'] = std_resid
df_fraude_ecommerce['valor_predito'] = modelo.predict()

# 3. Filtrando potenciais anomalias (Outliers)
# Adotado > 2 para alertas moderados e > 3 para alertas críticos
alertas_fraude = df_fraude_ecommerce[df_fraude_ecommerce['residuos_padronizados'] > 2].sort_values(by='residuos_padronizados', ascending=False)

print(f"Total de transações suspeitas encontradas: {len(alertas_fraude)}")
print("\nTop 10 transações para auditoria:")
print(alertas_fraude[['tempo_conta_dias', 'valor_transacao', 'valor_predito', 'residuos_padronizados']].head(10)) 


# In[0.12] Criação do score de risco

# Criando a lógica de categorias de risco
# 1. Definindo a função (ela precisa estar na memória)
def categorizar_risco(residuo):
    if residuo > 3:
        return '4. Crítico'
    elif residuo > 2:
        return '3. Alto'
    elif residuo > 1:
        return '2. Moderado'
    else:
        return '1. Baixo/Normal'

# 2. Aplicando ao dataframe correto (df_fraude_ecommerce)
# Criação da coluna 'categoria_risco' dentro do seu dataset
df_fraude_ecommerce['categoria_risco'] = df_fraude_ecommerce['residuos_padronizados'].apply(categorizar_risco)

# 3. Visualizando o resultado
contagem_risco = df_fraude_ecommerce['categoria_risco'].value_counts().sort_index()
print("Distribuição dos Alertas de Risco:")
print(contagem_risco)

# In[0.13] Criação do gráfico de alerta

# 1. Definindo as cores para cada nível de risco
cores_risco = {
    '1. Baixo/Normal': '#2ecc71',  # Verde
    '2. Moderado': '#f1c40f',     # Amarelo
    '3. Alto': '#e67e22',         # Laranja
    '4. Crítico': '#e74c3c'       # Vermelho
}

# 2. Preparando os dados
contagem_risco = df_fraude_ecommerce['categoria_risco'].value_counts().sort_index()

# 3. Criando o gráfico
plt.figure(figsize=(10, 6))
ax = sns.barplot(
    x=contagem_risco.values, 
    y=contagem_risco.index, 
    hue=contagem_risco.index, 
    palette=cores_risco, 
    legend=False
)

# Adicionando os números nas barras (labels)
for i, v in enumerate(contagem_risco.values):
    ax.text(v + 3, i, str(v), color='black', va='center', fontweight='bold')

plt.title('Distribuição de Alertas por Categoria de Risco', fontsize=15)
plt.xlabel('Quantidade de Transações')
plt.ylabel('Nível de Risco')
plt.xlim(0, max(contagem_risco.values) * 1.1)  # Dá um espaço para o texto
sns.despine() # Remove as bordas desnecessárias
plt.show()