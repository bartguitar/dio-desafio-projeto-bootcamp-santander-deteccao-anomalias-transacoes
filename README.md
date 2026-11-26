# 💳 Detecção de Fraude em Transações de Cartão de Crédito

#### Projeto desenvolvido como parte do Desafio de Projeto da **DIO (Digital Innovation One)**, **Bootcamp Santander Dados com Python e IA**, focado em Machine Learning aplicado a dados financeiros reais e altamente desbalanceados, acompanhado de um painel interativo em **Streamlit**.

> 🌐 **Acesse a aplicação online:** [Anti-Fraud AI Dashboard no Streamlit](https://gxynwdc2udp6rz7kbsznb5.streamlit.app/)

---

## 🛠️ Stack Tecnológica

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                     STACK TECNOLÓGICA DO PROJETO                          │
├───────────────────────────────────────────────────────────────────────────┤
│  🐍 Linguagem:        Python (3.10+)                                      │
│  📊 Manipulação:      Pandas • NumPy                                      │
│  📈 Visualização:     Matplotlib                                          │
│  🤖 Machine Learning: Scikit-Learn • XGBoost • Imbalanced-Learn (SMOTE)   │
│  🔍 Explicabilidade:  SHAP (Shapley Additive exPlanations)               │
│  🚀 Deploy & Web:     Streamlit                                           │
└───────────────────────────────────────────────────────────────────────────┘
```

| Biblioteca / Ferramenta | Finalidade e Aplicação no Projeto |
| :--- | :--- |
| **`Python (3.10+)`** | Linguagem principal de desenvolvimento do pipeline de dados e modelos. |
| **`Pandas`** | Carregamento da base via URL (`read_csv`), inspeção estrutural (`info`, `describe`), contagem de classes (`value_counts`) e criação da tabela consolidada de métricas. |
| **`NumPy`** | Transformação logarítmica (`np.log1p`) do atributo `Amount` para suavizar a assimetria na distribuição dos valores monetários. |
| **`Matplotlib`** | Construção das curvas ROC, Precision-Recall e dos gráficos de barras de importância de variáveis. |
| **`Scikit-Learn`** | Padronização (`StandardScaler`), divisão estratificada (`train_test_split`), modelos (`LogisticRegression`, `RandomForestClassifier`), orquestração em `Pipeline`, otimização de hiperparâmetros (`GridSearchCV`) e métricas (`classification_report`, `recall_score`, `precision_score`, `f1_score`, etc.). |
| **`Imbalanced-Learn`** | Aplicação do algoritmo **SMOTE** (*Synthetic Minority Over-sampling Technique*) para geração sintética de amostras da classe de fraude. |
| **`XGBoost`** | Algoritmo de Gradient Boosting com ponderação de pesos (`scale_pos_weight=10`) para captura agressiva de fraudes e extração de feature importance. |
| **`SHAP`** | Auditoria e explicabilidade do modelo com Teoria dos Jogos (`shap.Explainer` e `shap.plots.bar`), identificando a variável `V14` como a mais determinante. |
| **`Streamlit`** | Construção do dashboard web interativo (`app.py`) com KPIs executivos, comparativo dinâmico e simulador de limiar (*threshold*). |

---

## 📌 1. O Problema de Negócio

No setor bancário, fraudes financeiras representam um risco crítico. Neste conjunto de dados reais de transações de cartões europeus (284.807 compras), apenas **0,17%** das operações são fraudulentas (492 casos contra 284.315 legítimas).

### Por que a Acurácia Engana?
Se um modelo ingênuo simplesmente classificar todas as transações como "normais", ele atinge **99,83% de acurácia**, mas não detecta nenhuma fraude, gerando 100% de prejuízo financeiro. Por isso, a avaliação deste projeto foi conduzida estritamente pelas métricas da classe minoritária (`Class = 1`):
* **Recall (Revocação):** Percentual de fraudes reais que o modelo conseguiu interceptar (a métrica mais crítica).
* **Precisão:** De todas as transações marcadas como fraude, quantas realmente eram (impacto na experiência do cliente com alarmes falsos).
* **F1-Score:** Média harmônica equilibrando Precisão e Recall.
* **Curva Precision-Recall:** Métrica visual superior à Curva ROC em cenários com desbalanceamento severo.

---

## 🛠️ 2. Pipeline e Engenharia de Atributos

1. **Transformação Logarítmica (`np.log1p`):** Aplicada sobre o atributo `Amount` para suavizar a alta assimetria nos valores das transações.
2. **Padronização (`StandardScaler`):** Ajuste de escala integrado em `Pipeline` para evitar vazamento de dados (*data leakage*) e acelerar a convergência dos algoritmos.
3. **Divisão Estratificada (`stratify=y`):** Separação em 70% para treino e 30% para teste, preservando rigorosamente a taxa de 0,17% de fraudes em ambos os conjuntos.
4. **Técnicas de Balanceamento Analisadas:** Demonstração prática de Undersampling e Oversampling com **SMOTE** (*Synthetic Minority Over-sampling Technique*).

---

## 🤖 3. Modelos Treinados e Avaliados

Foram implementadas e comparadas 4 abordagens distintas:
1. **Regressão Logística (Baseline):** Modelo de referência linear.
2. **Regressão Logística com Pipeline e Limiar (Threshold = 0.3):** Redução do limiar de probabilidade de 0.5 para 0.3 a fim de aumentar a sensibilidade à fraude.
3. **Random Forest (Pesos Balanceados):** Floresta com `class_weight='balanced'`, penalizando com maior rigor o erro na classe minoritária.
4. **XGBoost (Gradient Boosting):** Algoritmo avançado com `scale_pos_weight=10` e busca de hiperparâmetros via `GridSearchCV` focado em Recall.

---

## 📊 4. Tabela Comparativa de Resultados (Conjunto de Teste)

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score | Acurácia Geral |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Pesos Balanceados)** | **76.35%** | **84.33%** | **0.80** | 100.00% |
| **XGBoost (`scale_pos_weight=10`)** | **75.68%** | **84.09%** | **0.80** | 100.00% |
| **Regressão Logística (Threshold = 0.3)** | 66.22% | 79.03% | 0.72 | 100.00% |
| **Regressão Logística (Baseline)** | 66.22% | 87.50% | 0.75 | 100.00% |

> **Vencedor:** O **Random Forest** apresentou o melhor equilíbrio prático, atingindo **76,35% de Recall** e **84,33% de Precisão**, sem comprometer a estabilidade do sistema.

---

## 🔍 5. Explicabilidade e Auditoria (SHAP e Feature Importance)

Em conformidade com regras regulatórias e de compliance bancário:
* O modelo foi auditado utilizando **SHAP** (*SHapley Additive exPlanations*) e **Feature Importance** do XGBoost.
* A variável **`V14`** foi identificada como o principal fator determinante de fraudes, seguida pelas variáveis `V10` e `V12`.

---

## 💰 6. Diferencial: Simulação de Impacto Financeiro (ROI)

Como evolução prática em relação ao código base da aula, foi implementada uma análise do retorno financeiro real no conjunto de teste:

* **Volume Financeiro Total em Risco:** `$ 19,311.89`
* **Volume Financeiro Salvo pelo Modelo:** **`$ 11,751.39`** (**60,9% do total**)
* **Prejuízo Residual (Fraudes não detectadas):** `$ 7,560.50`

---

## 🖥️ 7. Aplicação Web Interativa (Streamlit)

O projeto conta com um dashboard interativo construído em **Streamlit**, contendo:
* **Cards de KPIs Executivos:** Métricas de negócio em destaque (fraudes evitadas, volume financeiro salvo e taxas de acerto).
* **Comparativo de Modelos:** Visualização gráfica de Recall vs. Precisão.
* **Simulador de Limiar (*Threshold Slider*):** Controle deslizante que simula em tempo real o equilíbrio entre sensibilidade (Recall) e alarmes falsos (Precisão).
* **Auditoria Visual com SHAP:** Gráfico das variáveis mais influentes no bloqueio de transações.

---

## 📁 8. Estrutura do Repositório

```text
deteccao-fraude-cartao-credito/
├── app.py                     # Dashboard web interativo em Streamlit
├── requirements.txt           # Dependências do projeto completo
├── README.md                  # Documentação técnica e de negócio
└── notebook/
    └── dio_desafio_projeto_bootcamp_santander_deteccao_fraude_cartao_credito.ipynb  # Notebook com todas as análises e saídas salvas
```

---

## 🚀 9. Como Executar o Projeto

### Pré-requisitos
* Python 3.9 ou superior instalado.
* Git instalado.

### Passo 1: Clonar o repositório
```bash
git clone https://github.com/bartguitar/dio-desafio-projeto-bootcamp-santander-deteccao-anomalias-transacoes.git
cd deteccao-fraude-cartao-credito
```

### Passo 2: Criar e ativar um ambiente virtual
* **No Linux/macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```
* **No Windows:**
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```

### Passo 3: Instalar as dependências
```bash
pip install -r requirements.txt
```

### Passo 4: Executar a aplicação Streamlit
```bash
streamlit run app.py
```
O navegador abrirá automaticamente no endereço: `http://localhost:8501`.

---

### Execução via Google Colab / Jupyter Notebook
Caso deseje inspecionar ou executar o treinamento completo dos modelos:
1. Abra o arquivo `.ipynb` no [Google Colab](https://colab.research.google.com/);
2. O dataset é baixado automaticamente da nuvem (Storage público do TensorFlow), sem necessidade de downloads manuais;
3. Execute as células sequencialmente (`Ctrl + F9` ou `Ambiente de execução -> Executar tudo`).

---

## 👤 Autor

Desenvolvido por **[Adriel Bart]**  
*Estudante da DIO*  
- [LinkedIn](www.linkedin.com/in/adriel-bart-machado-89245010b)  
- [GitHub](https://github.com/bartguitar/dio-desafio-projeto-bootcamp-santander-deteccao-anomalias-transacoes.git)
