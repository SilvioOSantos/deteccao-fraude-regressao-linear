# Detecção de Anomalias em E-commerce: Regressão Linear Aplicada ao Risco e Fraude

Este projeto apresenta o desenvolvimento de um motor de regras estatístico para identificação de transações suspeitas em operações de e-commerce. Utilizando técnicas de modelagem clássica (Regressão Linear Simples e Análise de Resíduos), o modelo captura o comportamento temporal de contas novas e isola desvios críticos para atuação das mesas de auditoria/fraude.

## 📌 Contexto do Problema e Premissa de Negócio
No cenário de e-commerce e serviços financeiros, um indicador clássico de risco é a **antiguidade da conta**. Fraudadores costumam criar contas novas e tentar transacionar valores significativamente altos no menor espaço de tempo possível, antes que os mecanismos de segurança acionem bloqueios. 

A hipótese testada e validada neste projeto é: **Contas mais novas apresentam uma correlação inversa com o valor das transações, concentrando o maior risco de perda financeira.**

## 📊 Metodologia e Desenvolvimento

### 1. Modelagem Estatística
Foi estimado um modelo de regressão por Mínimos Quadrados Ordinários (OLS) utilizando a biblioteca `statsmodels`, obtendo a seguinte função matemática:

```text
Valor_Transação = 1224.62 - 2.56 × Tempo_Conta_Dias

* **Intercepto (R$ 1.224,62):** Representa o valor esperado para uma transação realizada no dia zero da abertura da conta.
* **Coeficiente Angular (-2,56):** Indica que, a cada dia adicional de antiguidade da conta, o valor esperado da transação diminui em média 2,56 unidades monetárias.

### 2. Validação dos Pressupostos (Diagnóstico do Modelo)
Para garantir a robustez das inferências, o modelo foi submetido a testes visuais de Homocedasticidade (espalhamento constante dos erros) e Normalidade (distribuição simétrica dos erros), confirmando que as inferências estatísticas são válidas e não enviesadas.
```markdown
![Painel de Diagnóstico do Modelo](gr%C3%A1fico%20de%20regress%C3%A3o%20e%20dispers%C3%A3o,%20homocedasticidade....png)

Os gráficos gerados na análise foram:
* **grafico de regressão e dispersão, homocedasticidade...:** Painel contendo a linha de tendência, o comportamento dos resíduos e o histograma de normalidade.

### 3. Motor de Risco e Detecção de Outliers
A identificação de anomalias foi estruturada com base nos **Resíduos Padronizados**. Quando um erro real está a múltiplos desvios padrão de distância da média (zero), ele indica uma transação cujo valor foi agressivamente superior ao que a idade da conta justificaria.

Foi aplicada a seguinte regra de corte (*thresholds*) para geração de alertas:
* **Resíduo Padronizado > 3:** Risco Crítico (Encaminhamento imediato para bloqueio/auditoria)
* **Resíduo Padronizado entre 2 e 3:** Risco Alto (Alerta para mesa de análise)
* **Resíduo Padronizado entre 1 e 2:** Risco Moderado
* **Resíduo Padronizado ≤ 1:** Baixo Risco / Normalidade

Os resultados consolidados dessa volumetria podem ser acompanhados no arquivo **grafico de alerta.png** anexado a esta pasta.
![Volumetria de Alertas por Risco](grafico%20de%20alerta.png)

## 🛠️ Tecnologias Utilizadas
* **Python 3.x**
* **Pandas & NumPy:** Manipulação de dados e cálculo de resíduos padronizados.
* **Statsmodels:** Estimação do modelo OLS e sumário estatístico.
* **Matplotlib & Seaborn:** Visualização de dados e gráficos de diagnóstico.
