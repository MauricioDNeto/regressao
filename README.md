# Regressão Tabular com Redes Neurais — California Housing

Projeto de Deep Learning desenvolvido para predição do valor mediano de imóveis na Califórnia (*California Housing Dataset*). O estudo compara um modelo clássico de **Regressão Linear** (*baseline*) com **seis arquiteturas de Redes Neurais Artificiais do tipo Multilayer Perceptron (MLP)** implementadas em TensorFlow/Keras (disponíveis no notebook [`regressão.ipynb`](regressão.ipynb)), investigando o impacto da profundidade, largura das camadas, regularização (*Dropout*), taxa de aprendizado (*learning rate*) e funções de ativação sobre o desempenho preditivo e a capacidade de generalização.

---

## 1. Introdução e Objetivo

A precificação de imóveis é um problema clássico de regressão tabular caracterizado por relações não-lineares entre fatores socioeconômicos, estruturais e geográficos. Modelos lineares tradicionais oferecem alta interpretabilidade e baixo custo computacional, mas tendem a apresentar viés elevado (*underfitting*) quando o fenômeno depende de interações complexas entre variáveis — como a combinação entre localização geográfica (`Latitude` e `Longitude`) e renda local (`MedInc`).

**Objetivo:** Construir, treinar e avaliar sistematicamente diferentes arquiteturas de redes neurais densas (MLPs) aplicadas ao *California Housing Dataset*, confrontando-as com um *baseline* de Regressão Linear para identificar quais configurações oferecem o melhor equilíbrio entre precisão preditiva, estabilidade de convergência e complexidade paramétrica.

---

## 2. Conjunto de Dados e Pré-processamento

Os dados são obtidos diretamente via `sklearn.datasets.fetch_california_housing` (originários do Censo da Califórnia de 1990) e contêm **20.640 amostras**, **8 atributos numéricos preditores**, **1 variável alvo** e **zero valores ausentes**.

### Descrição das Variáveis

| Variável | Tipo | Descrição |
| :--- | :---: | :--- |
| `MedInc` | Preditora | Renda mediana dos moradores no quarteirão (em dezenas de milhares de dólares — US$ 10.000) |
| `HouseAge` | Preditora | Idade mediana das residências no quarteirão (em anos) |
| `AveRooms` | Preditora | Número médio de cômodos por domicílio |
| `AveBedrms` | Preditora | Número médio de quartos por domicílio |
| `Population` | Preditora | População total residente no quarteirão |
| `AveOccup` | Preditora | Número médio de ocupantes por domicílio |
| `Latitude` | Preditora | Latitude geográfica do quarteirão |
| `Longitude` | Preditora | Longitude geográfica do quarteirão |
| **`MedHouseVal`** | **Alvo** | **Valor mediano dos imóveis no quarteirão (em centenas de milhares de dólares — US$ 100.000)** |

### Pipeline de Preparação dos Dados

1. **Análise Exploratória:** Cálculo da correlação linear de Pearson entre cada atributo e `MedHouseVal`. A renda mediana (`MedInc`) apresenta a maior correlação positiva com o preço dos imóveis (~`0,69`), enquanto variáveis geográficas (`Latitude` e `Longitude`) exibem correlação linear fraca isoladamente, demandando modelagem não-linear para capturar padrões espaciais (como proximidade do litoral e grandes centros urbanos).
2. **Particionamento Treino/Teste:** Divisão por amostragem aleatória em **80% para treino** (`16.512` amostras) e **20% para teste** (`4.128` amostras), com semente fixa `random_state=42`.
3. **Padronização (*Feature Scaling*):** Aplicação do `StandardScaler` ($\mu = 0$, $\sigma = 1$) ajustado **exclusivamente** sobre o conjunto de treino (`fit_transform`) e posteriormente aplicado ao conjunto de teste (`transform`). Esse procedimento evita vazamento de dados (*data leakage*) e garante estabilidade numérica durante o treinamento por gradiente descendente.

---

## 3. Arquitetura e Planejamento Experimental

Para assegurar reprodutibilidade entre execuções, foi fixada a semente global `keras.utils.set_random_seed(42)`. Todas as redes neurais foram construídas com a API `Sequential` do Keras, camada de entrada compatível com as 8 variáveis padronizadas e camada de saída linear de 1 neurônio (`Dense(1)`), adequada para regressão contínua.

### Hiperparâmetros Comuns de Treinamento

- **Otimizador:** Adam
- **Função de Perda (*Loss*):** MSE (*Mean Squared Error*)
- **Métrica Auxiliar:** MAE (*Mean Absolute Error*)
- **Validação Interna:** `validation_split=0.2` (20% dos dados de treino reservados para monitoramento da validação)
- **Tamanho do Lote e Épocas:** `batch_size=32`, limite máximo de `100` épocas
- **Critério de Parada:** `EarlyStopping` monitorando `val_loss` com `patience=10` e `restore_best_weights=True`

### Configurações Avaliadas

Além da **Regressão Linear** como referência inicial, foram projetadas 6 variações experimentais para isolar o efeito de cada decisão arquitetural:

| Modelo | Camadas Ocultas | Ativação | Dropout | Learning Rate | Batch Size | Hipótese Investigada |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Regressão Linear** | — | Linear | — | — | — | *Baseline* linear de referência |
| **A - Pequena (16)** | `[16]` | `relu` | `0.0` | `0.001` | `32` | Avaliar limitação de capacidade (*underfitting*) |
| **B - Base (64-32)** | `[64, 32]` | `relu` | `0.0` | `0.001` | `32` | Arquitetura de referência com duas camadas ocultas |
| **C - Profunda (128-64-32)** | `[128, 64, 32]` | `relu` | `0.0` | `0.001` | `32` | Avaliar ganho de expressividade vs. risco de *overfitting* |
| **D - Base + Dropout 0.2** | `[64, 32]` | `relu` | `0.2` | `0.001` | `32` | Verificar o impacto da regularização estocástica na generalização |
| **E - Base, lr alto (0.01)** | `[64, 32]` | `relu` | `0.0` | `0.010` | `32` | Analisar velocidade e estabilidade de convergência com passo maior |
| **F - Base com tanh** | `[64, 32]` | `tanh` | `0.0` | `0.001` | `32` | Comparar ativação suave simétrica (`tanh`) frente à `ReLU` |

---

## 4. Visualizações e Diagnósticos

O notebook gera quatro conjuntos principais de visualizações para diagnóstico exploratório e avaliação dos modelos:

1. **Gráfico de Barras de Correlação com `MedHouseVal`:** Exibe o coeficiente de Pearson de cada variável preditora em relação ao alvo, confirmando `MedInc` como o fator linear dominante e justificando a necessidade de redes neurais para explorar as demais dimensões.
2. **Curvas de Aprendizado (MSE de Treino e Validação em Escala Logarítmica):** Acompanha a evolução do erro ao longo das épocas até o acionamento do `EarlyStopping`. Permite diagnosticar visualmente:
   - *Underfitting* no **Modelo A**, cujas curvas estabilizam em patamar elevado;
   - Convergência rápida com maior oscilação no **Modelo E** (`lr=0.01`);
   - Maior distanciamento entre treino e validação no **Modelo C** (`[128, 64, 32]`).
3. **Gráfico Comparativo de Desempenho entre Modelos (RMSE no Teste):** Ordena todos os modelos pelo **RMSE no conjunto de teste**, evidenciando o salto de precisão das redes neurais (`0,518` a `0,568`) frente à Regressão Linear (`0,746`).
4. **Gráfico de Dispersão — Valores Reais vs. Valores Previstos (`C - Profunda`):** Compara as estimativas do modelo selecionado pelo critério de validação (`MSE val = 0,276`) com os valores observados no conjunto de teste em torno da reta identidade ($y = \hat{y}$). O gráfico evidencia boa aderência na faixa intermediária de preços e revela maior dispersão próximo ao teto de `5.0` (US$ 500.000), decorrente da censura superior presente no dataset original.

---

## 5. Resultados e Tabela Comparativa

A tabela abaixo consolida os resultados obtidos no conjunto de teste (`4.128` amostras) e na validação interna, ordenados pelo menor **MSE de validação**:

| Modelo | Parâmetros | MAE | RMSE | R² | Melhor Época | Tempo (s) | MSE Treino | MSE Validação |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C - Profunda (128-64-32)** | 11.521 | 0,356 | 0,527 | 0,788 | 56 | 71,087 | 0,206 | **0,276** |
| **F - Base com tanh** | 2.689 | **0,351** | **0,518** | **0,795** | 97 | 97,768 | 0,238 | 0,277 |
| **B - Base (64-32)** | 2.689 | 0,360 | 0,530 | 0,786 | 50 | 58,892 | 0,261 | 0,289 |
| **D - Base + Dropout 0.2** | 2.689 | 0,365 | 0,531 | 0,785 | 67 | 80,838 | 0,301 | 0,291 |
| **E - Base, lr alto (0.01)** | 2.689 | 0,368 | 0,539 | 0,779 | 35 | 44,464 | 0,272 | 0,292 |
| **A - Pequena (16)** | 161 | 0,395 | 0,568 | 0,754 | 80 | 84,273 | 0,305 | 0,340 |
| **Regressão Linear (baseline)** | 9 | 0,533 | 0,746 | 0,576 | — | — | — | — |

### Interpretação Prática das Métricas

Como `MedHouseVal` é medido em unidades de **US$ 100.000**:
- A **Regressão Linear** apresenta `MAE = 0,533` e `RMSE = 0,746`, o que corresponde a um erro médio absoluto de **US$ 53.300** por quarteirão e explica **57,6%** da variância (`R² = 0,576`).
- O **Modelo C (Profunda 128-64-32)**, selecionado automaticamente pelo menor MSE de validação (`0,276`), reduziu o RMSE em **29,4%** em relação à Regressão Linear (`RMSE = 0,527`, `MAE = 0,356` ou **US$ 35.600**, `R² = 0,788`).
- O **Modelo F (Base com `tanh`)** alcançou o melhor desempenho absoluto no conjunto de teste, reduzindo o erro médio absoluto para **US$ 35.100** (`MAE = 0,351`) e o RMSE para **US$ 51.800** (`RMSE = 0,518`), elevando a variância explicada para **79,5%** (`R² = 0,795`) — uma redução de **34,1%** no MAE e **30,6%** no RMSE em relação ao *baseline* linear.

---

## 6. Teste de Inferência em Bairro Inédito

Para validar o comportamento operacional do pipeline fora da amostra de treinamento, foi realizado um teste de inferência pontual utilizando o modelo selecionado pelo critério de validação (**`C - Profunda (128-64-32)`**) sobre a primeira amostra do conjunto de teste (**índice `20046`**), submetendo seus 8 atributos à transformação do `StandardScaler` ajustado exclusivamente no treino:

| Atributo | Valor da Amostra (`20046`) |
| :--- | :---: |
| `MedInc` | `1,681200` |
| `HouseAge` | `25,000000` |
| `AveRooms` | `4,192201` |
| `AveBedrms` | `1,022284` |
| `Population` | `1.392,000000` |
| `AveOccup` | `3,877437` |
| `Latitude` | `36,060000` |
| `Longitude` | `-119,010000` |

- **Valor Real Observado (`MedHouseVal`):** **US$ 47.700** (`0,477`)
- **Valor Previsto pela Rede Neural (`C - Profunda`):** **US$ 50.417** (`0,50417`)
- **Diferença Absoluta:** **US$ 2.717** (`5,7%` de desvio relativo)

O teste confirma que o fluxo de pré-processamento e inferência funciona corretamente de ponta a ponta sobre dados não vistos durante o ajuste dos pesos, produzindo uma estimativa bastante próxima do valor real do quarteirão.

---

## 7. Análise Crítica

1. **Superioridade da Modelagem Não-Linear:** Todas as seis arquiteturas neurais superaram com ampla margem a Regressão Linear (`R²` saltando de `0,576` para a faixa entre `0,754` e `0,795`). Isso demonstra que o valor imobiliário no dataset depende fortemente de interações não-lineares entre coordenadas geográficas, densidade populacional e renda.
2. **Capacidade Paramétrica vs. Overfitting (Modelos A, B e C):**
   - O **Modelo A (`[16]`)**, com apenas `161` parâmetros, sofreu restrição de capacidade (*underfitting*), registrando o pior desempenho entre as redes (`MSE val = 0,340` e `R² = 0,754`).
   - O **Modelo C (`[128, 64, 32]`)**, com `11.521` parâmetros (4,28× mais parâmetros que o Modelo B), alcançou o menor erro de validação (`0,276`), mas apresentou a maior folga entre erro de validação e treino (`0,276 - 0,206 = 0,070`), indicando início de sobreajuste (*overfitting*) sem superar o Modelo F no conjunto de teste.
3. **Efeito da Função de Ativação (`tanh` vs. `ReLU` — Modelo F vs. Modelo B):** Mantendo exatamente a mesma topologia (`[64, 32]`, `2.689` parâmetros) e taxa de aprendizado (`0.001`), a substituição de `ReLU` por `tanh` no **Modelo F** produziu os melhores resultados no conjunto de teste (`MAE = 0,351`, `RMSE = 0,518`, `R² = 0,795`). Como os atributos de entrada foram centralizados em zero pelo `StandardScaler`, a natureza suave e simétrica da `tanh` (saída em $[-1, 1]$) favoreceu o mapeamento contínuo das variáveis tabulares, demandando mais épocas para convergir (época `97`), mas entregando maior capacidade de generalização.
4. **Impacto da Regularização e da Taxa de Aprendizado (Modelos D e E):**
   - A inclusão de `Dropout(0.2)` no **Modelo D** aproximou os erros de treino (`0,301`) e validação (`0,291`), reduzindo o *overfitting*, porém causou leve subajuste (*underfitting*) em uma rede já compacta de 2 camadas.
   - A elevação do *learning rate* para `0.01` no **Modelo E** acelerou a parada antecipada (época `35`, menor tempo de execução: `44,464 s`), mas introduziu passos de atualização agressivos que impediram o refinamento fino dos pesos (`R² = 0,779`).
5. **Limitações Estruturais do Dataset:** O *California Housing* apresenta truncamento artificial dos valores máximos em `5.0` (US$ 500.000) e agrega informações no nível de quarteirão censitário, omitindo características individuais dos imóveis (padrão construtivo, conservação, área privativa). Esses fatores estabelecem um teto prático para o `R²` atingível apenas com esses 8 atributos.

---

## 8. Conclusões

- Redes neurais MLP são significativamente mais eficazes que a Regressão Linear para modelar o mercado imobiliário do *California Housing*, reduzindo o erro médio absoluto em cerca de **US$ 18.000** por quarteirão.
- Enquanto o **Modelo C — Profunda (`[128, 64, 32]`)** obteve o menor MSE na validação (`0,276`, redução de `29,4%` no RMSE sobre o *baseline*), o **Modelo F — Base com `tanh` (`[64, 32]`)** destacou-se como a escolha mais equilibrada em generalização: atingiu o menor MAE (`0,351`), o menor RMSE (`0,518`) e o maior R² (`0,795`) no conjunto de teste utilizando apenas `2.689` parâmetros, evitando o custo computacional e a folga de *overfitting* (`0,070`) observados na rede profunda.
- Como trabalhos futuros, recomenda-se a aplicação de validação cruzada *k-fold*, engenharia de atributos geográficos (como distância euclidiana/haversine para polos econômicos como São Francisco e Los Angeles) e comparação direta com métodos baseados em árvores de decisão (*Gradient Boosted Decision Trees*, como XGBoost e LightGBM).

---

## 9. Tecnologias Utilizadas e Referências

### Tecnologias Utilizadas
- **Python 3** & **Google Colab** (execução direta via botão *Open in Colab* no arquivo `regressão.ipynb`)
- **NumPy** & **Pandas** — Manipulação numérica e análise exploratória
- **Scikit-learn** — Carregamento do dataset, divisão treino/teste, `StandardScaler`, `LinearRegression` e métricas (`MAE`, `MSE`, `RMSE`, `R²`)
- **TensorFlow / Keras** — Construção, treinamento e *callbacks* (`EarlyStopping`) das redes neurais MLP
- **Matplotlib** — Geração dos gráficos de correlação, curvas de perda e dispersão real vs. previsto

### Referências
- **Pace, R. K., & Barry, R. (1997).** *Sparse Spatial Autoregressions*. Statistics & Probability Letters, 33(3), 291–297. (Fonte original do *California Housing Dataset*).
- **Pedregosa, F. et al. (2011).** *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
- **Chollet, F. et al. (2015).** *Keras Documentation*. Disponível em: https://keras.io/
- **Goodfellow, I., Bengio, Y., & Courville, A. (2016).** *Deep Learning*. MIT Press.
