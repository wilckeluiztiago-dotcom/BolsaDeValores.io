# Sistema de Predição da Bolsa Brasileira (B3)

Sistema quantitativo avançado para análise e predição de ativos da B3 utilizando modelos matemáticos sofisticados.

## 🚀 Funcionalidades

### Modelos Matemáticos
- **Merton Jump Diffusion (MJD)**: Captura saltos e "cisnes negros" no mercado
- **GARCH(1,1)**: Modelagem de volatilidade condicional com clustering
- **Heston**: Volatilidade estocástica correlacionada com preço

### Análises Estatísticas
- Testes de normalidade (Jarque-Bera, Kolmogorov-Smirnov)
- Métricas de risco: VaR, CVaR, Maximum Drawdown
- Indicadores de performance: Sharpe, Sortino, Calmar Ratios
- Análise de autocorrelação e testes de Ljung-Box

### Otimização de Portfólio
- Fronteira eficiente de Markowitz
- Portfólio de máximo Sharpe Ratio
- Portfólio de mínima variância
- Simulação de estratégias de rebalanceamento

### Banco de Dados
- SQLite para persistência de dados históricos
- Cache inteligente de calibrações
- Histórico de previsões e simulações

## 📦 Instalação

```bash
# Criar ambiente virtual
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instalar dependências
pip install -r requirements.txt
```

## 🎯 Como Usar

```bash
# Ativar ambiente virtual
source venv/bin/activate

# Executar terminal
streamlit run app/terminal.py
```

## 📊 Interface

O sistema possui 4 abas principais:

1. **Análise Individual**: Modelo Merton MJD com simulação Monte Carlo
2. **Comparação de Modelos**: Compara previsões de Merton, GARCH e Heston
3. **Análise de Risco**: Estatísticas, VaR, CVaR e testes de normalidade
4. **Portfólio**: Otimização multi-ativos com fronteira eficiente

## 🧠 Modelos Implementados

### Merton Jump Diffusion
```
dS_t = (μ - λk)S_t dt + σS_t dW_t + S_t(e^J - 1)dN_t
```
- Difusão browniana + saltos de Poisson
- Calibração via método dos momentos
- Ideal para mercados com alta volatilidade

### GARCH(1,1)
```
σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}
```
- Captura clustering de volatilidade
- Calibração via Maximum Likelihood
- Previsão de volatilidade futura

### Heston (Volatilidade Estocástica)
```
dS_t = μS_t dt + √v_t S_t dW₁
dv_t = κ(θ - v_t)dt + σ_v√v_t dW₂
```
- Variância como processo estocástico
- Correlação preço-volatilidade (leverage effect)
- Calibração via otimização global

## ⚠️ Aviso Legal

Este software é para fins educacionais e de pesquisa. **Não constitui recomendação de investimento**. Operações no mercado de renda variável envolvem risco de perda.

## 🛠️ Tecnologias

- Python 3.8+
- Streamlit (interface)
- NumPy, Pandas (computação)
- SciPy, Statsmodels (estatística)
- ARCH (GARCH models)
- CVXPY (otimização convexa)
- Plotly (visualização)
- SQLite (persistência)

## 👨‍💻 Autor

**Luiz Tiago Wilcke**

Sistema desenvolvido com matemática financeira pura, sem "caixas-pretas" de redes neurais.
