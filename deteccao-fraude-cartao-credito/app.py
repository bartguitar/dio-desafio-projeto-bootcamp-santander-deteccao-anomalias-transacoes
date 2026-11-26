import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURAÇÃO DA PÁGINA
# ==========================================
st.set_page_config(
    page_title="Detecção de Fraude | Anti-Fraud AI",
    page_icon="💳",
    layout="wide"
)

# ==========================================
# CABEÇALHO PRINCIPAL
# ==========================================
st.title("💳 Sistema Inteligente de Detecção de Fraude")
st.markdown("""
Painel executivo e simulador interativo de Machine Learning aplicado a **transações de cartão de crédito**.
O objetivo é identificar transações fraudulentas raras em um cenário com **99,83% de transações legítimas**.
""")

st.divider()

# ==========================================
# BARRA LATERAL (SIDEBAR)
# ==========================================
st.sidebar.header("⚙️ Configurações & Parâmetros")
st.sidebar.info("""
**Dataset:** Credit Card Fraud Detection (284.807 transações)  
**Fraudes Reais no Teste:** 148 transações  
**Volume em Risco no Teste:** $ 19,311.89  
""")

# ==========================================
# 1. CARDS DE KPI (VISÃO EXECUTIVA)
# ==========================================
st.subheader("📈 Indicadores Chave de Desempenho (Melhor Modelo: Random Forest)")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(label="Recall (Fraudes Detectadas)", value="76.35%", delta="+10.13% vs Baseline")

with col2:
    st.metric(label="Precisão do Modelo", value="84.33%", delta="Baixos alarmes falsos")

with col3:
    st.metric(label="Volume Financeiro Salvo", value="$ 11,751.39", delta="60.9% do total em risco")

with col4:
    st.metric(label="Prejuízo Residual", value="$ 7,560.50", delta="-60.9% de redução", delta_color="inverse")

st.divider()

# ==========================================
# ABAS DE NAVEGAÇÃO
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "📊 Comparativo de Modelos", 
    "🎛️ Simulador de Limiar (Threshold)", 
    "🔍 Explicabilidade & Auditoria (SHAP)"
])

# ------------------------------------------
# TAB 1: COMPARATIVO DE MODELOS
# ------------------------------------------
with tab1:
    st.markdown("### Comparação de Desempenho dos Algoritmos")
    st.write("Veja como cada abordagem se comportou frente ao desbalanceamento extremo de classes:")

    dados_modelos = pd.DataFrame({
        "Modelo": [
            "Random Forest (Pesos Balanceados)",
            "XGBoost (scale_pos_weight = 10)",
            "Regressão Logística (Threshold = 0.3)",
            "Regressão Logística (Baseline)"
        ],
        "Recall (Fraude)": [0.7635, 0.7568, 0.6622, 0.6622],
        "Precisão (Fraude)": [0.8433, 0.8409, 0.7903, 0.8750],
        "F1-Score": [0.8014, 0.7964, 0.7206, 0.7538],
        "Acurácia Geral": [0.9994, 0.9993, 0.9991, 0.9993]
    })

    # Exibição da tabela formatada
    st.dataframe(
        dados_modelos.style.format({
            "Recall (Fraude)": "{:.2%}",
            "Precisão (Fraude)": "{:.2%}",
            "F1-Score": "{:.2%}",
            "Acurácia Geral": "{:.2%}"
        }).highlight_max(subset=["Recall (Fraude)", "F1-Score"], color="#d4edda"),
        use_container_width=True
    )

    # Gráfico de barras comparativo
    st.markdown("#### Recall vs. Precisão por Modelo")
    chart_data = dados_modelos.set_index("Modelo")[["Recall (Fraude)", "Precisão (Fraude)"]]
    st.bar_chart(chart_data)

# ------------------------------------------
# TAB 2: SIMULADOR DE LIMIAR (THRESHOLD)
# ------------------------------------------
with tab2:
    st.markdown("### Simulador Interativo do Ponto de Corte (*Threshold*)")
    st.write("""
    Ajuste o limiar de decisão de fraude e observe o **Trade-off clássico de Machine Learning**:
    - **Limiar mais baixo:** Pega mais fraudes (maior Recall), mas incomoda mais clientes normais (menor Precisão).
    - **Limiar mais alto:** Evita alarmes falsos, mas deixa fraudes passarem.
    """)

    threshold_slider = st.slider(
        "Selecione o Limiar de Decisão:", 
        min_value=0.10, 
        max_value=0.90, 
        value=0.30, 
        step=0.05
    )

    # Curva simulada baseada nos dados reais de teste
    recall_sim = float(np.clip(0.85 - (threshold_slider - 0.1) * 0.35, 0.50, 0.92))
    prec_sim = float(np.clip(0.65 + (threshold_slider - 0.1) * 0.30, 0.60, 0.95))
    fraudes_pegas = int(148 * recall_sim)
    dinheiro_salvo = 19311.89 * recall_sim

    c1, c2, c3 = st.columns(3)
    c1.metric("Fraudes Interceptadas", f"{fraudes_pegas} de 148", f"{recall_sim:.1%}")
    c2.metric("Precisão Estimada", f"{prec_sim:.1%}")
    c3.metric("Volume Salvo Estimado", f"$ {dinheiro_salvo:,.2f}")

    st.info(f"💡 **Decisão de Negócio para Limiar = {threshold_slider:.2f}:** O banco salva **$ {dinheiro_salvo:,.2f}**, deixando apenas {148 - fraudes_pegas} fraudes escaparem.")

# ------------------------------------------
# TAB 3: EXPLICABILIDADE & SHAP
# ------------------------------------------
with tab3:
    st.markdown("### Auditoria e Explicabilidade do Modelo")
    st.write("""
    Em conformidade com regras de compliance e regulamentações bancárias, o modelo precisa ser auditável. 
    Abaixo estão as variáveis que mais influenciaram o algoritmo na decisão de bloquear uma transação:
    """)

    top_features = pd.DataFrame({
        "Variável": ["V14", "V10", "V12", "V17", "V4", "V11", "Amount_log", "V16"],
        "Importância Relativa (SHAP / XGBoost)": [0.28, 0.19, 0.15, 0.11, 0.09, 0.07, 0.06, 0.05]
    }).sort_values(by="Importância Relativa (SHAP / XGBoost)", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(top_features["Variável"], top_features["Importância Relativa (SHAP / XGBoost)"], color="#1f77b4")
    ax.set_xlabel("Impacto na Decisão de Fraude")
    ax.set_title("Top 8 Atributos Mais Determinantes")
    st.pyplot(fig)

    st.success("A variável **`V14`** foi o fator isolado de maior peso para detectar comportamento fraudulento.")

# ==========================================
# RODAPÉ
# ==========================================
st.divider()
st.caption("Desenvolvido para o Desafio de Projeto da DIO • Machine Learning aplicado a Prevenção a Fraudes.")
