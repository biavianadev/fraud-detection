# Detecção de Fraudes em Transações de Cartão de Crédito

## 1. Sobre o projeto

Este projeto foi desenvolvido como parte do bootcamp Santander & DIO — Dados com Python e IA, com o objetivo de aplicar técnicas de análise de dados e Machine Learning à identificação de transações fraudulentas de cartão de crédito.

O principal desafio consiste no elevado desbalanceamento entre as classes, exigindo a utilização de métricas de avaliação adequadas à identificação de eventos raros.

O projeto contempla desde a exploração e preparação dos dados até o treinamento, a avaliação, a otimização e a explicabilidade dos modelos de classificação.

---

## 2. Objetivos

- Explorar e preparar uma base de dados real.
- Compreender os desafios da classificação desbalanceada.
- Treinar e comparar diferentes modelos de Machine Learning.
- Investigar o impacto das estratégias de balanceamento.
- Avaliar o efeito da alteração do limiar de decisão.
- Otimizar hiperparâmetros utilizando validação cruzada.
- Interpretar as previsões do modelo utilizando SHAP.

---

## 3. Base de dados

O conjunto de dados contém 284.807 transações de cartão de crédito, distribuídas em 31 colunas, sem valores ausentes.

Descrição das variáveis

Variável| Descrição
|-----|----|
"Time"| Tempo decorrido desde a primeira transação registrada.
"Amount"| Valor da transação.
"V1" a "V28"| Variáveis transformadas por PCA para preservar a privacidade.
"Class"| Variável-alvo: 0 para transações legítimas e 1 para fraudes.

Distribuição das classes

Classe| Quantidade| Proporção
|-----|----|-----
Transações legítimas| 284.315| 99,8273%
Transações fraudulentas| 492| 0,1727%
Total| 284.807| 100%

Devido ao elevado desbalanceamento, um modelo que classificasse todas as transações como legítimas apresentaria aproximadamente 99,83% de acurácia, mesmo sem identificar nenhuma fraude.

Por esse motivo, a acurácia isoladamente não é uma métrica adequada para avaliar o desempenho dos modelos neste problema.

A base de dados é carregada diretamente pelo notebook, sem necessidade de armazenar o arquivo CSV no repositório.

Fonte: "Credit Card Fraud Detection — Dataset" (https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

---

## 4. Tecnologias utilizadas

Tecnologia| Aplicação
|-----|----|
Python| Linguagem de programação
Pandas| Manipulação e exploração dos dados
NumPy| Operações numéricas
Matplotlib| Visualização dos dados e resultados
Scikit-learn| Pré-processamento, modelagem e avaliação
Imbalanced-learn| Estratégias de balanceamento
XGBoost| Modelagem preditiva
SHAP| Explicabilidade do modelo
Google Colab| Ambiente de desenvolvimento

---

## 5. Metodologia

### 5.1. Análise exploratória dos dados

Inicialmente, foram realizadas as seguintes etapas:

- Carregamento e inspeção da base de dados.
- Verificação das dimensões e dos tipos de dados.
- Verificação de valores ausentes.
- Análise da distribuição das classes.
- Visualização do desbalanceamento em escala logarítmica.

### 5.2. Engenharia de atributos e preparação dos dados

A variável "Amount" foi submetida a uma transformação logarítmica utilizando "np.log1p()", originando a variável "Amount_log", com o objetivo de reduzir a assimetria dos valores das transações.

Os dados foram divididos em conjuntos de treinamento e teste, utilizando amostragem estratificada e "random_state=42" para garantir a reprodutibilidade da divisão.

Conjunto| Transações legítimas| Fraudes| Total
|-----|----|-----|----
Treinamento (70%)| 199.020| 344| 199.364
Teste (30%)| 85.295| 148| 85.443

A padronização dos atributos foi incorporada ao Pipeline da regressão logística, evitando que informações do conjunto de teste influenciassem o ajuste do pré-processamento.

### 5.3. Estratégias de balanceamento

Foram exploradas três abordagens para lidar com o desbalanceamento:

- **Undersampling:** redução da quantidade de observações da classe majoritária.
- **SMOTE:** geração de observações sintéticas da classe minoritária.
- **Pesos de classe:** atribuição de maior importância à classe minoritária durante o treinamento.

As técnicas de reamostragem foram aplicadas exclusivamente aos dados de treinamento.

Estratégia| Classe legítima| Classe fraudulenta
|-----|----|-----
Distribuição original| 199.020| 344
Undersampling| 344| 344
SMOTE| 199.020| 199.020

O conjunto de teste permaneceu com sua distribuição original.

### 5.4. Modelos de classificação

Foram utilizados três algoritmos de Machine Learning:

- **Regressão logística:** utilizada como modelo de referência (baseline), integrada a um Pipeline de padronização.
- **Random Forest:** conjunto de árvores de decisão, utilizando "class_weight="balanced"" para lidar com o desbalanceamento.
- **XGBoost:** algoritmo baseado em Gradient Boosting, utilizando "scale_pos_weight=10" para aumentar o peso da classe minoritária.

---

## 6. Métricas de avaliação

Devido ao desbalanceamento da base, a avaliação priorizou métricas relacionadas à classe de fraude.

Métrica| Interpretação
|-----|----|
Precisão (Precision)| Proporção das transações sinalizadas como fraude que realmente eram fraudulentas.
Recall| Proporção das fraudes reais identificadas pelo modelo.
F1-score| Média harmônica entre precisão e recall.
ROC-AUC| Capacidade de discriminação entre as classes.
Curva Precision-Recall| Relação entre precisão e recall para diferentes limiares de decisão.

O recall recebeu especial atenção devido à importância de reduzir a quantidade de fraudes não identificadas.

Entretanto, a precisão também foi considerada, uma vez que falsos positivos podem resultar em sinalizações ou bloqueios indevidos de transações legítimas.

---

## 7. Resultados

### 7.1. Comparação dos modelos

Os resultados abaixo correspondem às métricas da classe de fraude no conjunto de teste.

Modelo| Precisão| Recall| F1-score
|-----|----|-----|-----
Regressão logística| 85,98%| 62,16%| 72,16%
Random Forest| 83,70%| 76,35%| 79,86%
XGBoost| 94,26%| 77,70%| 85,19%
XGBoost otimizado| ≈ 80%| ≈ 80%| ≈ 80%

As métricas do XGBoost otimizado estão arredondadas conforme o relatório de classificação.

O XGBoost original apresentou a maior precisão e o maior F1-score entre os quatro modelos apresentados.

O Random Forest apresentou desempenho intermediário, enquanto a regressão logística apresentou menor capacidade de identificar fraudes utilizando o limiar padrão.

### 7.2. Curvas ROC e Precision-Recall

A regressão logística apresentou uma área sob a curva ROC (ROC-AUC) de aproximadamente 0,9566, indicando boa capacidade de discriminação entre as classes.

Entretanto, seu recall no limiar padrão foi de aproximadamente 62%, demonstrando que uma ROC-AUC elevada não implica necessariamente uma alta taxa de detecção de fraudes em um limiar específico.

A curva Precision-Recall complementou a avaliação, permitindo analisar o compromisso entre a identificação de fraudes e a ocorrência de falsos positivos.

### 7.3. Ajuste do limiar de decisão

Foi investigado o impacto da redução do limiar de classificação da regressão logística de 0,5 para 0,3.

Limiar| Precisão| Recall| F1-score
|-----|----|-----|-----
0,5| 86%| 62%| 72%
0,3| 80%| 66%| 72%

Valores arredondados conforme os relatórios de classificação.

A redução do limiar aumentou o recall em aproximadamente quatro pontos percentuais, permitindo identificar uma parcela maior das fraudes.

Em contrapartida, a precisão diminuiu aproximadamente seis pontos percentuais, enquanto o F1-score permaneceu aproximadamente constante.

Para fins exploratórios, o limiar de 0,3 foi escolhido como alternativa ao limiar padrão quando a prioridade é aumentar a detecção de fraudes.

Sua adoção definitiva exigiria uma avaliação em dados de validação independentes e uma análise dos custos associados aos erros de classificação.

### 7.4. Otimização de hiperparâmetros

O "GridSearchCV" foi utilizado para testar diferentes configurações do XGBoost por meio de validação cruzada.

As configurações avaliadas foram:

- **"n_estimators":** 50 e 100.
- **"max_depth":** 3 e 5.
- **Validação cruzada:** 3 divisões.
- **Métrica de seleção:** recall.

A melhor configuração encontrada foi:

Hiperparâmetro| Resultado
|-----|----|
"n_estimators"| 50
"max_depth"| 3
Recall médio na validação cruzada| 82,85%

No conjunto de teste, o modelo otimizado apresentou precisão, recall e F1-score de aproximadamente 80%.

A otimização aumentou o recall em relação ao XGBoost original, mas reduziu sua precisão e seu F1-score.

Esse resultado demonstra que a otimização de uma métrica específica não implica necessariamente uma melhoria em todas as métricas de desempenho.

---

## 8. Experimento adicional: comparação das estratégias de balanceamento

Como contribuição individual ao projeto apresentado durante as aulas, foi realizada uma investigação do impacto de diferentes estratégias de balanceamento sobre o desempenho da regressão logística.

Foram comparados três cenários:

1. Treinamento com a distribuição original dos dados.
2. Undersampling utilizando RandomUnderSampler.
3. Oversampling utilizando SMOTE.

Foi utilizado o Pipeline da biblioteca Imbalanced-learn para integrar a padronização dos atributos, a reamostragem e o treinamento do modelo.

Todos os modelos foram avaliados no mesmo conjunto de teste, preservando sua distribuição original.

Resultados do experimento

Estratégia| Precisão| Recall| F1-score
|-----|----|------|----
Sem balanceamento| 85,98%| 62,16%| 72,16%
Undersampling| 5,84%| 87,84%| 10,95%
SMOTE| 6,20%| 87,16%| 11,59%

Considerando as 148 fraudes presentes no conjunto de teste:

Estratégia| Fraudes identificadas| Fraudes não identificadas
|-----|----|----
Sem balanceamento| 92| 56
Undersampling| 130| 18
SMOTE| 129| 19

Análise dos resultados

O undersampling apresentou o maior recall, identificando aproximadamente 88% das fraudes reais.

O SMOTE apresentou um desempenho semelhante, com precisão e F1-score ligeiramente superiores aos do undersampling.

Entretanto, ambas as técnicas provocaram uma redução expressiva da precisão, indicando uma elevada ocorrência de falsos positivos.

A regressão logística sem balanceamento apresentou o maior F1-score, demonstrando um melhor equilíbrio entre precisão e recall nas condições avaliadas.

Os resultados evidenciam que o balanceamento das classes não garante uma melhoria generalizada do desempenho. A escolha da estratégia deve considerar os objetivos da aplicação e os custos associados aos erros de classificação.

---

## 9. Importância das variáveis e explicabilidade

A interpretação do XGBoost original foi realizada por meio da importância dos atributos e da biblioteca SHAP.

### 9.1. Importância dos atributos

A análise de importância atribuída pelo XGBoost destacou principalmente as variáveis:

- V14
- V10
- V17
- V4
- V12

A variável V14 apresentou a maior importância segundo o critério utilizado pelo modelo.

### 9.2. Explicabilidade global com SHAP

A análise global foi realizada utilizando uma amostra aleatória e reproduzível de 100 transações do conjunto de teste.

Os atributos com maior contribuição média em magnitude foram:

Variável| Média do valor absoluto de SHAP
|-----|----|
V4| 1,71
V14| 1,29
V12| 0,50
V3| 0,41
V10| 0,40

As variáveis V4 e V14 apresentaram as maiores contribuições individuais médias para as previsões na amostra analisada.

As diferenças entre o gráfico de importância do XGBoost e o gráfico SHAP decorrem dos diferentes critérios utilizados por essas abordagens.

### 9.3. Explicabilidade local com SHAP

Para a análise individual, foi selecionada a transação com maior probabilidade estimada de fraude entre as 100 observações da amostra.

A probabilidade estimada pelo modelo foi de aproximadamente 0,04085%, resultando em uma classificação como transação legítima no limiar padrão.

O gráfico waterfall permitiu visualizar quais atributos contribuíram para aumentar ou diminuir a saída do modelo.

Entre as contribuições observadas, a variável V4 apresentou uma influência negativa relevante, enquanto V3 e V17 contribuíram positivamente para a saída do modelo.

Os valores SHAP representam contribuições para a saída do modelo, expressa neste caso em log-odds, e não diretamente em pontos percentuais de probabilidade.

Como as variáveis V1 a V28 foram transformadas por PCA, não é possível associá-las diretamente às características comerciais originais das transações.

Além disso, a importância de uma variável não implica uma relação de causalidade.

---

## 10. Melhorias em relação ao projeto original

Além das etapas desenvolvidas durante as aulas, foram realizadas as seguintes adaptações:

- Ampliação da análise exploratória dos dados.
- Visualização da distribuição das classes em escala logarítmica.
- Incorporação da padronização ao Pipeline da regressão logística, evitando vazamento de dados.
- Aplicação das técnicas de reamostragem exclusivamente aos dados de treinamento.
- Comparação experimental entre undersampling, SMOTE e treinamento sem balanceamento.
- Padronização dos atributos antes da aplicação do SMOTE no experimento comparativo.
- Organização das métricas em tabelas e gráficos comparativos.
- Aprimoramento da visualização da importância das variáveis.
- Avaliação do modelo otimizado pelo GridSearchCV no conjunto de teste.
- Seleção de uma amostra aleatória reproduzível para a análise SHAP.
- Inclusão de uma explicação individual utilizando o gráfico waterfall.
- Documentação das etapas e decisões metodológicas ao longo do notebook.

---

## 11. Conclusão

O projeto permitiu explorar os principais desafios associados à classificação de dados desbalanceados, desde a preparação dos dados até a interpretação das previsões dos modelos.

Entre os principais resultados, destacam-se:

- O XGBoost original apresentou o maior F1-score, de 85,19%, e a maior precisão, de 94,26%, entre as configurações avaliadas.
- A otimização de hiperparâmetros aumentou o recall do XGBoost para aproximadamente 80%, embora com redução da precisão e do F1-score.
- A redução do limiar de decisão da regressão logística aumentou o recall de aproximadamente 62% para 66%.
- O undersampling apresentou o maior recall entre todos os experimentos, alcançando 87,84%, porém com precisão de apenas 5,84%.
- O SMOTE também aumentou a capacidade de identificar fraudes, mas apresentou uma redução expressiva da precisão.
- A análise SHAP destacou as variáveis V4 e V14 como as mais influentes individualmente, em magnitude média, na amostra analisada.

Considerando o F1-score como critério de comparação, o XGBoost original apresentou o melhor equilíbrio entre precisão e recall.

Os experimentos demonstraram que a escolha de um modelo de detecção de fraudes não deve considerar apenas uma métrica, mas também o contexto do problema e as consequências dos falsos positivos e falsos negativos.

---

## 12. Limitações e trabalhos futuros

Este projeto possui caráter educacional e exploratório, não constituindo um sistema de detecção de fraudes validado para utilização em produção.

A comparação dos limiares de decisão foi realizada diretamente no conjunto de teste. Em uma abordagem mais rigorosa, a seleção do limiar deveria ocorrer em um conjunto de validação independente.

Além disso, a análise SHAP foi limitada a uma amostra de 100 transações, restringindo a generalização das interpretações.

Como possibilidades de evolução, destacam-se:

- Ampliar a busca de hiperparâmetros.
- Investigar proporções intermediárias de reamostragem.
- Selecionar o limiar de decisão em um conjunto de validação independente.
- Investigar os custos associados aos falsos positivos e falsos negativos.
- Avaliar a calibração das probabilidades.
- Explorar outros algoritmos de classificação.
- Investigar estratégias de validação temporal.
- Ampliar a amostra utilizada na análise SHAP, incluindo transações efetivamente fraudulentas.
- Avaliar a estabilidade dos resultados em diferentes conjuntos de dados.

---

## 13. Estrutura do repositório

- **"fraud_detection.ipynb":** notebook contendo a análise, os códigos, os experimentos, os gráficos e os resultados.
- **"README.md":** documentação do projeto.

---

## 14. Como executar

1. Acesse o arquivo "fraud_detection.ipynb".
2. Abra o notebook no Google Colab.
3. Instale as dependências necessárias, caso não estejam disponíveis no ambiente.
4. Execute todas as células sequencialmente.

A base de dados será carregada automaticamente a partir do endereço informado no notebook.

---

## 15. Créditos

Projeto desenvolvido para fins educacionais a partir das aulas e orientações da Expert Isadora, durante o bootcamp Santander & DIO — Dados com Python e IA.

Foram realizadas adaptações metodológicas, experimentos adicionais e análises comparativas com o objetivo de aprofundar a compreensão das técnicas de classificação desbalanceada e explicabilidade em Machine Learning.
