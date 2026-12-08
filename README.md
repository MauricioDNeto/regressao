# Análise Comparativa de Arquiteturas e Hiperparâmetros em Redes Neurais MLP para Regressão Imobiliária (California Housing)

Projeto desenvolvido para a **Unidade III da disciplina de Aprendizado Profundo (2026.2)**, na categoria **Regressão e Dados Tabulares**.

## 1. Introdução e Objetivo

A precificação de imóveis é um problema clássico de regressão em dados tabulares que envolve interações não lineares entre fatores socioeconômicos, estruturais e geográficos. Enquanto modelos lineares assumem uma relação puramente aditiva e proporcional entre as variáveis e o preço, redes neurais profundas aprendem representações intermediárias capazes de capturar efeitos combinados, como a valorização associada à renda média de um bairro em conjunto com sua localização geográfica.

O objetivo deste trabalho é estimar o valor mediano das residências (`MedHouseVal`, em unidades de US$ 100.000) em diferentes setores censitários (*block groups*) da Califórnia utilizando **Redes Neurais Artificiais (Multilayer Perceptron - MLP)**. Para tornar o comportamento da rede transparente e justificar as escolhas de projeto, o código compara um modelo clássico de **Regressão Linear** (*baseline*) com **seis configurações controladas de MLP**, avaliando o impacto da capacidade da rede, da regularização, da taxa de aprendizado e da função de ativação sobre o erro de generalização.

## 2. Conjunto de Dados e Pré-processamento

### 2.1. Estrutura dos Dados e Correlação
Utilizou-se o dataset **California Housing** (Pace & Barry, 1997), carregado via `fetch_california_housing(as_frame=True)` da biblioteca `scikit-learn`. O conjunto possui **20.640 registros** e **9 colunas** (8 variáveis preditoras numéricas e 1 variável alvo), sem valores ausentes:

| Variável | Descrição |
| :--- | :--- |
| `MedInc` | Renda mediana dos moradores do setor (em dezenas de milhares de US$) |
| `HouseAge` | Idade mediana das residências no setor (em anos) |
| `AveRooms` | Número médio de cômodos por domicílio |
| `AveBedrms` | Número médio de quartos por domicílio |
| `Population` | População total residente no setor |
| `AveOccup` | Número médio de ocupantes por domicílio |
| `Latitude` | Latitude geográfica do setor |
| `Longitude` | Longitude geográfica do setor |
| **`MedHouseVal`** | **Variável alvo: valor mediano das casas (em centenas de milhares de US$)** |

Na etapa exploratória, o código calcula a correlação de Pearson de cada atributo com `MedHouseVal` e gera um gráfico de barras horizontais. A renda mediana (`MedInc`, $r \approx 0,69$) apresenta a maior associação linear positiva com o preço dos imóveis, seguida pelo número médio de cômodos (`AveRooms`) e pelas coordenadas geográficas (`Latitude` e `Longitude`).

### 2.2. Divisão Treino/Teste e Normalização
* **Particionamento:** Os dados são divididos em **80% para treino** (16.512 amostras) e **20% para teste** (4.128 amostras) com semente fixa (`random_state=42`). Durante o treinamento das redes neurais, 20% do conjunto de treino é separado internamente para validação (`validation_split=0.2`).
* **Padronização (Z-score):** Como os atributos possuem ordens de grandeza muito diferentes (por exemplo, `Population` na casa dos milhares e `AveBedrms` próximo de 1), aplica-se o `StandardScaler` ($\mu = 0, \sigma = 1$). O ajuste (`fit_transform`) ocorre **apenas no conjunto de treino**, aplicando-se somente `transform` no teste para evitar vazamento de dados (*data leakage*). Todos os modelos utilizam exatamente as mesmas partições normalizadas.

## 3. Arquitetura e Planejamento Experimental

### 3.1. Construção Dinâmica dos Modelos
Uma função única (`criar_modelo`) instancia qualquer uma das arquiteturas em **TensorFlow / Keras** a partir de um dicionário de hiperparâmetros:
* **Reprodutibilidade:** Antes de criar cada rede, a semente é reiniciada com `keras.utils.set_random_seed(42)` para garantir que as diferenças entre os resultados venham exclusivamente das configurações testadas, e não da inicialização aleatória dos pesos.
* **Camadas:** Camada de entrada com 8 neurônios, seguida pelas camadas ocultas densas (`Dense`) com a função de ativação definida e camadas opcionais de `Dropout` após cada camada oculta. A saída possui 1 neurônio (`Dense(1)`) sem função de ativação, adequado para regressão contínua.
* **Compilação:** Utiliza o otimizador `Adam` com taxa de aprendizado configurável, função de perda Erro Quadrático Médio (`mse`) e monitoramento adicional do Erro Médio Absoluto (`mae`).

### 3.2. Configurações Avaliadas
A **Configuração B (`64-32`)** atua como arquitetura de referência. Cada uma das demais configurações altera **apenas um hiperparâmetro por vez** em relação à base, mantendo `batch_size = 32`:

| Configuração | Camadas Ocultas | Ativação | Dropout | Taxa de Aprendizado (`lr`) | Parâmetros | Pergunta Investigada |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A - Pequena (16)** | `[16]` | `relu` | `0.0` | `0.001` | 161 | Uma rede simples de 1 camada já captura o padrão dos dados? |
| **B - Base (64-32)** | `[64, 32]` | `relu` | `0.0` | `0.001` | 2.689 | Configuração de referência equilibrada |
| **C - Profunda (128-64-32)** | `[128, 64, 32]` | `relu` | `0.0` | `0.001` | 11.521 | Aumentar profundidade e neurônios melhora a precisão? |
| **D - Base + Dropout 0.2** | `[64, 32]` | `relu` | `0.2` | `0.001` | 2.689 | Desligar 20% dos neurônios no treino reduz o *overfitting*? |
| **E - Base, lr alto (0.01)** | `[64, 32]` | `relu` | `0.0` | `0.01` | 2.689 | Um passo 10x maior acelera o treino ou gera instabilidade? |
| **F - Base com tanh** | `[64, 32]` | `tanh` | `0.0` | `0.001` | 2.689 | A ativação tangente hiperbólica tem desempenho próximo à ReLU? |

### 3.3. Protocolo de Treinamento e Critério de Seleção
* **Treinamento e Parada Antecipada:** Todas as redes são treinadas por até **100 épocas** com `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`. Caso o erro de validação não melhore por 10 épocas consecutivas, o treino é interrompido e os pesos da melhor época são restaurados.
* **Seleção Sem Vazamento do Teste:** A melhor configuração é escolhida automaticamente pelo menor **`MSE validação`**. O conjunto de teste (4.128 amostras) permanece isolado e serve apenas para a avaliação final imparcial.

## 4. Visualizações e Diagnósticos Gerados pelo Código

Ao ser executado, o notebook produz quatro saídas gráficas e um diagnóstico textual automático:
1. **Correlação das Variáveis:** Gráfico de barras horizontais mostrando o peso linear de cada atributo em relação a `MedHouseVal`.
2. **Curvas de Aprendizado (Treino vs. Validação):** Dois gráficos lado a lado em escala logarítmica exibindo a evolução do `MSE` por época para todas as 6 redes. Se a curva de treino continua caindo enquanto a de validação sobe, há sinal de *overfitting*. Na configuração com `Dropout`, a perda de treino aparece mais alta porque é calculada com parte dos neurônios desativados durante o ajuste.
3. **Comparação de Erro no Teste:** Gráfico de barras horizontais ordenando todos os modelos (incluindo a Regressão Linear) pelo `RMSE` no conjunto de teste.
4. **Valores Reais vs. Previstos:** Gráfico de dispersão da configuração vencedora comparado à reta diagonal vermelha de previsão perfeita, acompanhado do cálculo percentual de redução de `RMSE` em relação ao *baseline* linear e da diferença entre `MSE validação` e `MSE treino`.

## 5. Resultados, Análise Crítica e Conclusões

### 5.1. Tabela Comparativa das Configurações
A tabela registra o total de parâmetros treináveis, a época de menor erro de validação, o tempo de execução, o erro interno (`MSE treino` e `MSE validação`) e as métricas finais no conjunto de teste (**MAE**, **RMSE** e **$R^2$**):

| Modelo | Parâmetros | Melhor Época | Tempo (s) | MSE Treino | MSE Validação | MAE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Linear (*Baseline*) | 9 | N/A | N/A | N/A | N/A | 0,533 | 0,746 | 0,576 |
| A - Pequena (16) | 161 | - | - | - | - | - | - | - |
| B - Base (64-32) | 2.689 | - | - | - | - | - | - | - |
| C - Profunda (128-64-32) | 11.521 | - | - | - | - | - | - | - |
| D - Base + Dropout 0.2 | 2.689 | - | - | - | - | - | - | - |
| E - Base, lr alto (0.01) | 2.689 | - | - | - | - | - | - | - |
| F - Base com tanh | 2.689 | - | - | - | - | - | - | - |

### 5.2. Teste de Inferência em Bairro Inédito
Ao final do script, a primeira amostra do conjunto de teste (índice `20046`, com `MedInc = 1,68`, `HouseAge = 25`, `AveRooms = 4,19`, `Latitude = 36,06` e `Longitude = -119,01`) é transformada pelo mesmo `StandardScaler` do treino e submetida à melhor rede selecionada, comparando o valor previsto em dólares com o valor real de **US$ 47.700**.

### 5.3. Análise Crítica e Limitações
* **Ganho sobre o Modelo Linear:** As redes neurais capturam interações espaciais e socioeconômicas não lineares que a Regressão Linear não consegue representar, reduzindo significativamente o erro quadrático e elevando o $R^2$.
* **Equilíbrio entre Capacidade e Regularização:** A comparação entre as variantes A, B, C e D evidencia o ponto em que o aumento de parâmetros deixa de gerar ganhos relevantes na validação e mostra como o `Dropout` atua na diferença entre erro de treino e validação.
* **Efeito Teto do Dataset:** No gráfico de dispersão, nota-se um corte vertical em `y = 5,0` (US$ 500.000). Isso acontece porque o censo original truncou os valores dos imóveis acima de US$ 500 mil, limitando a precisão das previsões na faixa superior de preços.

### 5.4. Conclusões e Trabalhos Futuros
A estruturação do experimento em múltiplas configurações controladas torna o comportamento da MLP explicável e fundamenta empiricamente a escolha da arquitetura vencedora. Como melhorias futuras, recomenda-se a criação de atributos geográficos derivados (distância aos principais centros urbanos da Califórnia), validação cruzada *k-fold* e busca automatizada de hiperparâmetros.

## 6. Tecnologias e Referências
* **Arquivo Principal:** `regressao_california_housing_comparacao_configs.ipynb`
* **Linguagem e Bibliotecas:** Python 3, NumPy, Pandas, Matplotlib, Scikit-Learn e TensorFlow / Keras.
* **Dataset:** Pace, R. Kelley, and Ronald Barry. *"Sparse spatial autoregressions."* Statistics & Probability Letters 33.3 (1997): 291-297.
