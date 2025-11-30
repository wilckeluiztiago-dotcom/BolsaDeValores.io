"""
Terminal B3 Premium - Dashboard Financeiro Avançado

Interface moderna com renderização LaTeX de equações e design premium.

Autor: Luiz Tiago Wilcke
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Adiciona raiz ao path
sys.path.append(str(Path(__file__).parent.parent))

from dados.carregador import CarregadorB3
from modelos.merton import ModeloMerton
from modelos.garch import ModeloGARCH
from modelos.heston import ModeloHeston
from motor.calibracao import CalibradorMerton
from analise.estatisticas import AnalisadorEstatistico
from portfolio.otimizador import OtimizadorPortfolio
import config

st.set_page_config(
    page_title="Terminal B3 Premium",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Premium com Gradientes e Design Moderno
st.html("""
<style>
    /* Gradiente de fundo premium */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #0f1419 100%);
        color: #e0e0e0;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    
    /* Header com brilho */
    .main-header {
        background: linear-gradient(90deg, #00d4ff 0%, #7928ca 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 212, 255, 0.3);
        text-align: center;
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    /* Cards de modelo */
    .model-card {
        background: linear-gradient(135deg, #1e2139 0%, #2a2d4a 100%);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .model-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 24px rgba(0, 212, 255, 0.4);
    }
    
    /* Equações matemáticas */
    .equation-box {
        background: rgba(255, 255, 255, 0.05);
        border-left: 4px solid #00d4ff;
        padding: 1rem 1.5rem;
        margin: 1rem 0;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
    }
    
    /* Métricas estilizadas */
    .metric-container {
        background: linear-gradient(135deg, #2d3561 0%, #1f2347 100%);
        border: 1px solid rgba(121, 40, 202, 0.3);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        background: linear-gradient(90deg, #00d4ff, #7928ca);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Inputs customizados */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.08);
        color: #e0e0e0;
        border: 2px solid rgba(0, 212, 255, 0.3);
        border-radius: 8px;
        padding: 0.75rem;
        font-size: 1.1rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #00d4ff;
        box-shadow: 0 0 15px rgba(0, 212, 255, 0.4);
    }
    
    /* Botões premium */
    .stButton > button {
        background: linear-gradient(90deg, #00d4ff 0%, #7928ca 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.4);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 212, 255, 0.6);
    }
    
    /* Abas estilizadas */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 8px 8px 0 0;
        color: #a0a0a0;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #2d3561 0%, #1f2347 100%);
        border-color: #00d4ff;
        color: #00d4ff;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        color: #00d4ff;
        font-weight: 600;
    }
    
    /* Alertas informativos */
    .info-box {
        background: rgba(0, 212, 255, 0.1);
        border-left: 4px solid #00d4ff;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: rgba(255, 193, 7, 0.1);
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #1a1f3a 0%, #0f1419 100%);
    }
    
    /* Tabelas */
    .dataframe {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
    }
</style>
""")
def main():
    # Header Premium
    st.html("""
    <div class="main-header">
        <h1>📈 TERMINAL B3 PREMIUM</h1>
        <p style="color: rgba(255,255,255,0.9); font-size: 1.1rem; margin-top: 0.5rem;">
            Análise Quantitativa Profissional • Modelos Matemáticos Avançados
        </p>
    </div>
    """)
    
    # Sidebar com informações
    with st.sidebar:
        st.markdown("### 🎯 Sobre o Sistema")
        st.info("""
        Sistema de análise quantitativa para a Bolsa Brasileira (B3) utilizando 
        modelos matemáticos de ponta sem "caixas-pretas" de IA.
        """)
        
        with st.expander("📚 Modelos Disponíveis"):
            st.html("""
            - **Merton MJD**: Saltos e cisnes negros
            - **GARCH(1,1)**: Volatilidade condicional  
            - **Heston**: Vol estocástica
            """)
        
        with st.expander("📊 Análises Oferecidas"):
            st.html("""
            - VaR e CVaR (3 métodos)
            - Sharpe, Sortino, Calmar
            - Testes de normalidade
            - Fronteira eficiente
            """)
        
        st.markdown("---")
        st.markdown("**Autor:** Luiz Tiago Wilcke")
        st.markdown("**Versão:** 2.0 Premium")
    
    # Input de ticker
    col_input, col_btn = st.columns([3, 1])
    ticker_input = col_input.text_input(
        "🔍 Digite o código do ativo:",
        value="^BVSP",
        placeholder="Ex: PETR4, VALE3, ^BVSP"
    ).upper()
    
    executar = col_btn.button("▶️ ANALISAR", use_container_width=True)
    
    if not executar:
        mostrar_intro()
        return
    
    # Carrega dados
    try:
        with st.spinner(f"🔄 Carregando dados de {ticker_input}..."):
            carregador = CarregadorB3(ticker_input)
            df = carregador.obter_dados()
        st.success(f"✅ Dados carregados: {len(df)} registros")
    except Exception as e:
        st.error(f"❌ Erro ao carregar dados: {e}")
        return
    
    # Sistema de Abas
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 MERTON MJD",
        "🔬 COMPARAÇÃO",
        "⚠️ ANÁLISE DE RISCO",
        "💼 PORTFÓLIO"
    ])
    
    with tab1:
        aba_merton(ticker_input, df)
    
    with tab2:
        aba_comparacao_modelos(ticker_input, df)
    
    with tab3:
        aba_analise_risco(ticker_input, df)
    
    with tab4:
        aba_portfolio()


def mostrar_intro():
    """Tela inicial com explicações dos modelos"""
    st.markdown("## 🎓 Modelos Matemáticos Implementados")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.html("""
        <div class="model-card">
            <h3 style="color: #00d4ff;">🎲 Merton Jump Diffusion</h3>
            <p><strong>Captura "cisnes negros" no mercado</strong></p>
        </div>
        """)
        
        st.latex(r"""
        dS_t = (\mu - \lambda k) S_t dt + \sigma S_t dW_t + S_t(e^J - 1)dN_t
        """)
        
        with st.expander("📖 Explicação"):
            st.html("""
            **Componentes:**
            - **Difusão Browniana** (σS dW): Volatilidade contínua normal
            - **Saltos de Poisson** (dN): Eventos raros mas impactantes
            - **λ**: Intensidade dos saltos (saltos/ano)
            - **J ~ N(μⱼ, σⱼ)**: Distribuição do tamanho dos saltos
            
            **Quando usar:** Mercados com alta volatilidade e choques frequentes (ideal para B3)
            """)
    
    with col2:
        st.html("""
        <div class="model-card">
            <h3 style="color: #7928ca;">📉 GARCH(1,1)</h3>
            <p><strong>Volatilidade que muda ao longo do tempo</strong></p>
        </div>
        """)
        
        st.latex(r"""
        \sigma^2_t = \omega + \alpha \cdot r^2_{t-1} + \beta \cdot \sigma^2_{t-1}
        """)
        
        with st.expander("📖 Explicação"):
            st.html("""
            **Parâmetros:**
            - **ω (omega)**: Volatilidade base constante
            - **α (alpha)**: Reação a choques recentes (efeito ARCH)
            - **β (beta)**: Persistência da volatilidade (efeito GARCH)
            - **α + β**: Persistência total (deve ser < 1)
            
            **Quando usar:** Captura "clustering" de volatilidade (períodos calmos seguidos de turbulentos)
            """)
    
    with col3:
        st.html("""
        <div class="model-card">
            <h3 style="color: #ff006e;">🌊 Heston (Vol Estocástica)</h3>
            <p><strong>Volatilidade como processo aleatório</strong></p>
        </div>
        """)
        
        st.latex(r"""
        \begin{aligned}
        dS_t &= \mu S_t dt + \sqrt{v_t} S_t dW_1 \\
        dv_t &= \kappa(\theta - v_t)dt + \sigma_v \sqrt{v_t} dW_2
        \end{aligned}
        """)
        
        with st.expander("📖 Explicação"):
            st.html("""
            **Parâmetros:**
            - **κ (kappa)**: Velocidade de reversão à média
            - **θ (theta)**: Variância de longo prazo
            - **σᵥ**: Volatilidade da volatilidade
            - **ρ**: Correlação preço-volatilidade (leverage effect)
            
            **Quando usar:** Mercados onde volatilidade varia muito (captura efeito "smile" de opções)
            """)
    
    st.markdown("---")
    st.html("""
    <div class="info-box">
        <h4>💡 Dica: Comece com o Ibovespa (^BVSP)</h4>
        <p>O índice Ibovespa é ideal para primeiros testes pois tem muitos dados históricos e representa o mercado brasileiro como um todo.</p>
    </div>
    """)


def aba_merton(ticker, df):
    """Aba 1: Modelo Merton MJD com explicações"""
    
    st.markdown("### 📈 Análise com Modelo Merton (Jump Diffusion)")
    
    # Explicação do modelo
    with st.expander("🎓 Entenda o Modelo Merton MJD"):
        col1, col2 = st.columns([2, 1])
        with col1:
            st.html("""
            O modelo de Merton (1976) é ideal para o mercado brasileiro porque:
            
            1. **Captura saltos súbitos** causados por notícias políticas/econômicas
            2. **Não assume normalidade** dos retornos (permite caudas gordas)
            3. **Separa** volatilidade normal da volatilidade de eventos extremos
            
            **Equação completa:**
            """)
            st.latex(r"""
            S_t = S_0 \exp\left[(\mu - \frac{\sigma^2}{2} - \lambda k)t + \sigma W_t + \sum_{i=1}^{N_t} J_i\right]
            """)
        with col2:
            st.info("""
            **Parâmetros calibrados:**
            - μ: Drift (retorno médio)
            - σ: Vol difusiva
            - λ: Taxa de saltos
            - μⱼ, σⱼ: Dist. saltos
            """)
    
    # Gráfico de preços
    st.markdown("#### 📊 Histórico de preços (últimos 6 meses)")
    df_recent = df.tail(126)
    fig_candle = go.Figure(data=[go.Candlestick(
        x=df_recent.index,
        open=df_recent['Open'],
        high=df_recent['High'],
        low=df_recent['Low'],
        close=df_recent['Close'],
        name=ticker
    )])
    fig_candle.update_layout(
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(26, 31, 58, 0.5)',
        font=dict(color='#e0e0e0')
    )
    st.plotly_chart(fig_candle, use_container_width=True)
    
    # Calibração
    with st.spinner("🔧 Calibrando modelo Merton..."):
        calibrador = CalibradorMerton(df)
        params_merton = calibrador.calibrar()
    
    # Métricas em cards
    st.markdown("#### 📊 Parâmetros Calibrados")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-container">
            <div style="color: #a0a0a0; font-size: 0.9rem;">PREÇO ATUAL</div>
            <div class="metric-value">R$ {params_merton['S0']:.2f}</div>
        </div>
        """)
    
    with col2:
        st.markdown(f"""
        <div class="metric-container">
            <div style="color: #a0a0a0; font-size: 0.9rem;">VOLATILIDADE (σ)</div>
            <div class="metric-value">{params_merton['sigma']:.1%}</div>
        </div>
        """)
    
    with col3:
        st.markdown(f"""
        <div class="metric-container">
            <div style="color: #a0a0a0; font-size: 0.9rem;">TAXA SALTOS (λ)</div>
            <div class="metric-value">{params_merton['lambda_j']:.1f}/ano</div>
        </div>
        """)
    
    with col4:
        st.markdown(f"""
        <div class="metric-container">
            <div style="color: #a0a0a0; font-size: 0.9rem;">IMPACTO MÉDIO</div>
            <div class="metric-value">{params_merton['mu_j']:.1%}</div>
        </div>
        """)
    
    # Simulação Monte Carlo
    with st.spinner("⚡ Rodando simulação Monte Carlo (2000 cenários)..."):
        modelo_merton = ModeloMerton(params_merton)
        tempos, trajetorias = modelo_merton.simular(1.0, 1/252, 2000)
        dias = tempos * 252
    
    # Projeções
    st.markdown("#### 🎯 Projeção Probabilística (1 ano)")
    
    final_prices = trajetorias[-1, :]
    percentis = {
        1: np.percentile(final_prices, 1),
        5: np.percentile(final_prices, 5),
        50: np.percentile(final_prices, 50),
        95: np.percentile(final_prices, 95),
        99: np.percentile(final_prices, 99)
    }
    
    # Tabela estilizada
    risk_data = pd.DataFrame({
        "CENÁRIO": ["💥 Crash (1%)", "📉 Pessimista (5%)", "➡️ Base (50%)", "📈 Otimista (95%)", "🚀 Lua (99%)"],
        "PREÇO PROJETADO": [f"R$ {percentis[p]:.2f}" for p in [1, 5, 50, 95, 99]],
        "VARIAÇÃO": [f"{(percentis[p]/params_merton['S0']-1)*100:+.1f}%" for p in [1, 5, 50, 95, 99]]
    })
    st.dataframe(risk_data, use_container_width=True, hide_index=True)
    
    # Cone de probabilidade
    st.markdown("#### 🌈 Cone de Probabilidade Futura")
    fig_cone = go.Figure()
    
    # Amostras (mais transparentes)
    subset = trajetorias[:, :30]
    for i in range(subset.shape[1]):
        fig_cone.add_trace(go.Scatter(
            x=dias, y=subset[:, i],
            mode='lines',
            line=dict(color='rgba(0, 212, 255, 0.08)', width=1),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # Percentis coloridos
    fig_cone.add_trace(go.Scatter(
        x=dias, y=np.percentile(trajetorias, 50, axis=1),
        mode='lines', line=dict(color='#00d4ff', width=3), name='Mediana (50%)'
    ))
    fig_cone.add_trace(go.Scatter(
        x=dias, y=np.percentile(trajetorias, 5, axis=1),
        mode='lines', line=dict(color='#ff006e', width=2, dash='dot'), name='Risco 5%'
    ))
    fig_cone.add_trace(go.Scatter(
        x=dias, y=np.percentile(trajetorias, 95, axis=1),
        mode='lines', line=dict(color='#7928ca', width=2, dash='dot'), name='Alvo 95%'
    ))
    
    fig_cone.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(26, 31, 58, 0.5)',
        height=500,
        font=dict(color='#e0e0e0'),
        xaxis_title="Dias Úteis",
        yaxis_title="Preço (BRL)",
        legend=dict(bgcolor='rgba(0,0,0,0.5)')
    )
    st.plotly_chart(fig_cone, use_container_width=True)


def aba_comparacao_modelos(ticker, df):
    """Aba 2: Comparação dos 3 modelos"""
    st.markdown("### 🔬 Comparação: Merton vs GARCH vs Heston")
    
    st.info("⚡ Calibrando os 3 modelos simultaneamente. Heston pode demorar ~60s...")
    
    retornos = df['RetornoLog'].values
    precos = df['Preco'].values
    
    col1, col2, col3 = st.columns(3)
    
    # Merton
    with col1:
        with st.spinner("Calibrando Merton..."):
            calibrador_merton = CalibradorMerton(df)
            params_merton = calibrador_merton.calibrar()
            modelo_merton = ModeloMerton(params_merton)
            _, traj_merton = modelo_merton.simular(1.0, 1/252, 1000)
        
        st.success("✅ **Merton MJD**")
        st.metric("Vol Difusiva", f"{params_merton['sigma']:.2%}")
        st.metric("Intensidade Saltos", f"{params_merton['lambda_j']:.1f}/ano")
        st.metric("Impacto Médio", f"{params_merton['mu_j']:.2%}")
    
    # GARCH
    with col2:
        with st.spinner("Calibrando GARCH..."):
            modelo_garch = ModeloGARCH()
            params_garch = modelo_garch.calibrar(retornos)
            _, traj_garch = modelo_garch.simular(precos[-1], 1.0, 1/252, 1000)
        
        st.success("✅ **GARCH(1,1)**")
        st.metric("Persistência (α+β)", f"{params_garch['alpha']+params_garch['beta']:.4f}")
        st.metric("Alpha (ARCH)", f"{params_garch['alpha']:.4f}")
        st.metric("Beta (GARCH)", f"{params_garch['beta']:.4f}")
    
    # Heston
    with col3:
        with st.spinner("Calibrando Heston..."):
            modelo_heston = ModeloHeston()
            params_heston = modelo_heston.calibrar(precos, retornos)
            _, traj_heston = modelo_heston.simular(1.0, 1/252, 1000)
        
        st.success("✅ **Heston (Vol Estoc.)**")
        st.metric("κ (Reversão)", f"{params_heston['kappa']:.3f}")
        st.metric("σᵥ (Vol da Vol)", f"{params_heston['sigma_v']:.3f}")
        st.metric("ρ (Correlação)", f"{params_heston['rho']:.3f}")
    
    # Gráfico comparativo
    st.markdown("#### 📊 Previsão Mediana (1 ano)")
    dias = np.linspace(0, 252, traj_merton.shape[0])
    
    fig_comp = go.Figure()
    
    fig_comp.add_trace(go.Scatter(
        x=dias, y=np.percentile(traj_merton, 50, axis=1),
        mode='lines', name='Merton MJD', line=dict(color='#00d4ff', width=3)
    ))
    fig_comp.add_trace(go.Scatter(
        x=dias, y=np.percentile(traj_garch, 50, axis=1),
        mode='lines', name='GARCH', line=dict(color='#ffa500', width=3)
    ))
    fig_comp.add_trace(go.Scatter(
        x=dias, y=np.percentile(traj_heston, 50, axis=1),
        mode='lines', name='Heston', line=dict(color='#ff006e', width=3)
    ))
    
    fig_comp.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(26, 31, 58, 0.5)',
        height=500,
        font=dict(color='#e0e0e0'),
        xaxis_title="Dias Úteis",
        yaxis_title="Preço (BRL)",
        legend=dict(bgcolor='rgba(0,0,0,0.5)')
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    
    # Análise interpretativa
    st.markdown("#### 🎯 Interpretação dos Resultados")
    col1, col2 = st.columns(2)
    
    with col1:
        st.html("""
        **Qual modelo usar?**
        - **Merton**: Melhor para capturar eventos extremos (eleições, crises)
        - **GARCH**: Ideal para previsão de volatilidade de curto prazo
        - **Heston**: Mais realista para precificação de opções
        """)
    
    with col2:
        st.markdown(f"""
        **Diagnósticos:**
        - GARCH estacionário? {"✅ Sim" if params_garch['alpha']+params_garch['beta'] < 1 else "⚠️ Não"}
        - Heston válido? ("✅ Sim" if modelo_heston.metricas.get('condicao_feller', 0) > 1 else "⚠️ Verificar")
        - Merton detectou saltos? {"✅ Sim" if params_merton['lambda_j'] > 1 else "⚠️ Poucos"}
        """)


def aba_analise_risco(ticker, df):
    """Aba 3: Análises estatísticas"""
    st.markdown("### ⚠️ Análise Quantitativa de Risco")
    
    retornos = df['RetornoLog'].dropna().values
    precos = df['Preco'].values
    
    analisador = AnalisadorEstatistico(retornos)
    relatorio = analisador.relatorio_completo(precos, taxa_livre_risco=0.10)
    
    # Métricas principais
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📈 Retorno Anual", f"{relatorio['descritivas']['media_anual']:.2%}")
    col2.metric("📊 Volatilidade", f"{relatorio['descritivas']['volatilidade_anual']:.2%}")
    col3.metric("⚡ Sharpe Ratio", f"{relatorio['performance']['sharpe_ratio']:.2f}")
    col4.metric("🎯 Sortino Ratio", f"{relatorio['performance']['sortino_ratio']:.2f}")
    
    # VaR
    st.markdown("#### 💣 Value at Risk (VaR 95%)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Histórico", f"{relatorio['risco']['var_95_historico']*100:.2f}%", help="Baseado em dados reais")
    col2.metric("Paramétrico", f"{relatorio['risco']['var_95_parametrico']*100:.2f}%", help="Assume normalidade")
    col3.metric("CVaR 95%", f"{relatorio['risco']['cvar_95']*100:.2f}%", help="Perda média quando excede VaR")
    
    # Teste de normalidade
    st.markdown("#### 🔬 Teste de Normalidade")
    norm_test = relatorio['normalidade']
    
    col1, col2 = st.columns(2)
    with col1:
        jb_rejeita = norm_test['jarque_bera']['rejeita_normalidade']
        st.markdown(f"""
        **Teste Jarque-Bera:**
        - Estatística: {norm_test['jarque_bera']['estatistica']:.2f}
        - P-valor: {norm_test['jarque_bera']['p_valor']:.4f}
        - **Resultado:** {"❌ Rejeita normalidade" if jb_rejeita else "✅ Não rejeita"}
        """)
    
    with col2:
        st.markdown(f"""
        **Momentos da Distribuição:**
        - Skewness: {norm_test['momentos']['skewness']:.3f}
        - Kurtosis: {norm_test['momentos']['kurtosis_excess']:.3f}
        - **Interpretação:** {norm_test['momentos']['interpretacao']}
        """)
    
    # Distribuição de retornos
    st.markdown("#### 📊 Distribuição de Retornos vs Normal Teórica")
    fig_dist = go.Figure()
    
    fig_dist.add_trace(go.Histogram(
        x=retornos * 100,
        nbinsx=50,
        name='Retornos Empíricos',
        marker_color='#00d4ff',
        opacity=0.7
    ))
    
    x_norm = np.linspace(retornos.min(), retornos.max(), 100) * 100
    y_norm = (1 / (np.std(retornos) * np.sqrt(2 * np.pi))) * \
             np.exp(-0.5 * ((x_norm/100 - np.mean(retornos)) / np.std(retornos)) ** 2)
    y_norm *= len(retornos) * (retornos.max() - retornos.min()) / 50 * 100
    
    fig_dist.add_trace(go.Scatter(
        x=x_norm, y=y_norm,
        mode='lines',
        name='Normal Teórica',
        line=dict(color='#ff006e', width=3, dash='dash')
    ))
    
    fig_dist.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(26, 31, 58, 0.5)',
        height=400,
        font=dict(color='#e0e0e0'),
        xaxis_title="Retorno Diário (%)",
        yaxis_title="Frequência"
    )
    st.plotly_chart(fig_dist, use_container_width=True)


def aba_portfolio():
    """Aba 4: Otimização de portfólio"""
    st.markdown("### 💼 Otimização de Portfólio (Markowitz)")
    
    with st.expander("🎓 Entenda a Teoria de Markowitz"):
        col1, col2 = st.columns([2, 1])
        with col1:
            st.html("""
            A **Teoria Moderna de Portfólios** (Markowitz, 1952) busca otimizar a relação risco-retorno:
            
            **Objetivo:** Minimizar risco para um dado retorno (ou maximizar retorno para um dado risco)
            
            **Fronteira Eficiente:** Conjunto de portfólios ótimos (não existe combinação melhor)
            """)
            st.latex(r"""
            \begin{aligned}
            \text{min} \quad & w^T \Sigma w \\
            \text{s.t.} \quad & w^T \mu = r_{target} \\
            & \sum w_i = 1, \quad w_i \geq 0
            \end{aligned}
            """)
        with col2:
            st.info("""
            **Símbolos:**
            - w: Pesos dos ativos
            - Σ: Matriz de covariância
            - μ: Retornos esperados
            - r_target: Retorno alvo
            """)
    
    tickers_input = st.text_input(
        "📝 Digite os tickers separados por vírgula:",
        value="PETR4,VALE3,ITUB4",
        placeholder="Ex: PETR4,VALE3,ITUB4,WEGE3"
    )
    
    if not tickers_input or len(tickers_input.split(',')) < 2:
        st.warning("⚠️ Digite pelo menos 2 ativos para otimização")
        return
    
    tickers = [t.strip().upper() for t in tickers_input.split(',')]
    
    # Carrega dados
    with st.spinner(f"🔄 Carregando dados de {len(tickers)} ativos..."):
        dfs = {}
        for ticker in tickers:
            try:
                carregador = CarregadorB3(ticker)
                dfs[ticker] = carregador.obter_dados()
            except Exception as e:
                st.error(f"❌ Erro ao carregar {ticker}: {e}")
                return
    
    retornos_df = pd.DataFrame({
        ticker: dfs[ticker]['RetornoLog']
        for ticker in tickers
    }).dropna()
    
    otimizador = OtimizadorPortfolio(tickers, retornos_df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🎯 Portfólio Máximo Sharpe")
        portfolio_sharpe = otimizador.portfolio_max_sharpe(taxa_livre_risco=0.10)
        
        st.metric("Retorno Esperado", f"{portfolio_sharpe['retorno_esperado']:.2%}")
        st.metric("Risco (Vol)", f"{portfolio_sharpe['risco']:.2%}")
        st.metric("Sharpe Ratio", f"{portfolio_sharpe['sharpe']:.2f}")
        
        st.markdown("**Alocação:**")
        for ticker, peso in sorted(portfolio_sharpe['pesos'].items(), key=lambda x: -x[1]):
            st.progress(peso, text=f"{ticker}: {peso*100:.1f}%")
    
    with col2:
        st.markdown("#### 🛡️ Portfólio Mínima Variância")
        portfolio_minvar = otimizador.portfolio_min_variancia()
        
        st.metric("Retorno Esperado", f"{portfolio_minvar['retorno_esperado']:.2%}")
        st.metric("Risco (Vol)", f"{portfolio_minvar['risco']:.2%}")
        st.metric("Sharpe Ratio", f"{portfolio_minvar['sharpe']:.2f}")
        
        st.markdown("**Alocação:**")
        for ticker, peso in sorted(portfolio_minvar['pesos'].items(), key=lambda x: -x[1]):
            st.progress(peso, text=f"{ticker}: {peso*100:.1f}%")
    
    # Fronteira eficiente
    st.markdown("#### 📈 Fronteira Eficiente de Markowitz")
    
    with st.spinner("🔧 Calculando fronteira eficiente (100 portfolios)..."):
        fronteira = otimizador.fronteira_eficiente(num_pontos=100)
    
    fig_front = go.Figure()
    
    # Fronteira
    fig_front.add_trace(go.Scatter(
        x=fronteira['risco'],
        y=fronteira['retorno'],
        mode='lines',
        name='Fronteira Eficiente',
        line=dict(color='#00d4ff', width=3)
    ))
    
    # Portfólios especiais
    fig_front.add_trace(go.Scatter(
        x=[portfolio_sharpe['risco']],
        y=[portfolio_sharpe['retorno_esperado']],
        mode='markers',
        name='Max Sharpe',
        marker=dict(color='#ffd700', size=20, symbol='star', line=dict(color='white', width=2))
    ))
    
    fig_front.add_trace(go.Scatter(
        x=[portfolio_minvar['risco']],
        y=[portfolio_minvar['retorno_esperado']],
        mode='markers',
        name='Min Variância',
        marker=dict(color='#7928ca', size=15, symbol='diamond', line=dict(color='white', width=2))
    ))
    
    fig_front.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(26, 31, 58, 0.5)',
        height=500,
        font=dict(color='#e0e0e0'),
        xaxis_title="Risco (Volatilidade Anual)",
        yaxis_title="Retorno Esperado (Anual)",
        legend=dict(bgcolor='rgba(0,0,0,0.5)')
    )
    st.plotly_chart(fig_front, use_container_width=True)


if __name__ == "__main__":
    main()
