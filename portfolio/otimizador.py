"""
Otimizador de Portfólio - Teoria Moderna de Portfólios

Implementa otimização de Markowitz, fronteira eficiente,
e simulação de estratégias de rebalanceamento.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
import cvxpy as cp
from typing import Dict, List, Tuple
from scipy.optimize import minimize

class OtimizadorPortfolio:
    def __init__(self, tickers: List[str], retornos_historicos: pd.DataFrame):
        """
        Args:
            tickers: Lista de tickers dos ativos
            retornos_historicos: DataFrame com retornos diários (colunas = tickers)
        """
        self.tickers = tickers
        self.retornos = retornos_historicos[tickers].dropna()
        
        # Calcula matriz de covariância e retornos médios
        self.retornos_medios = self.retornos.mean() * 252  # Anualizado
        self.cov_matrix = self.retornos.cov() * 252
        
    # ========== FRONTEIRA EFICIENTE ==========
    
    def fronteira_eficiente(self, num_pontos: int = 100) -> pd.DataFrame:
        """
        Calcula a fronteira eficiente de Markowitz.
        
        Returns:
            DataFrame com pesos, retorno, risco e Sharpe para cada portfólio
        """
        n = len(self.tickers)
        
        # Range de retornos target
        ret_min = self.retornos_medios.min()
        ret_max = self.retornos_medios.max()
        retornos_target = np.linspace(ret_min, ret_max, num_pontos)
        
        fronteira = []
        
        for ret_target in retornos_target:
            # Otimização: min w' Σ w
            # s.t. w' μ = ret_target
            #      sum(w) = 1
            #      w >= 0
            
            w = cp.Variable(n)
            objetivo = cp.quad_form(w, self.cov_matrix.values)
            
            restricoes = [
                w @ self.retornos_medios.values == ret_target,
                cp.sum(w) == 1,
                w >= 0
            ]
            
            problema = cp.Problem(cp.Minimize(objetivo), restricoes)
            
            try:
                problema.solve(solver=cp.OSQP, verbose=False)
                
                if problema.status == 'optimal':
                    pesos = w.value
                    risco = np.sqrt(objetivo.value)
                    sharpe = ret_target / risco if risco > 0 else 0
                    
                    fronteira.append({
                        'retorno': ret_target,
                        'risco': risco,
                        'sharpe': sharpe,
                        **{ticker: peso for ticker, peso in zip(self.tickers, pesos)}
                    })
            except:
                continue
        
        return pd.DataFrame(fronteira)
    
    # ========== PORTFÓLIOS ESPECIAIS ==========
    
    def portfolio_max_sharpe(self, taxa_livre_risco: float = 0.0) -> Dict:
        """
        Otimiza para máximo Índice de Sharpe.
        """
        n = len(self.tickers)
        
        def objetivo_negativo(w):
            ret = w @ self.retornos_medios.values
            vol = np.sqrt(w @ self.cov_matrix.values @ w)
            sharpe = (ret - taxa_livre_risco) / vol if vol > 0 else 0
            return -sharpe  # Minimiza negativo = maximiza
        
        restricoes = (
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # Soma = 1
        )
        bounds = tuple((0, 1) for _ in range(n))  # Sem short selling
        
        x0 = np.ones(n) / n  # Inicial: equal weight
        
        resultado = minimize(
            objetivo_negativo,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=restricoes
        )
        
        pesos = resultado.x
        retorno = pesos @ self.retornos_medios.values
        risco = np.sqrt(pesos @ self.cov_matrix.values @ pesos)
        
        return {
            'pesos': {ticker: peso for ticker, peso in zip(self.tickers, pesos)},
            'retorno_esperado': retorno,
            'risco': risco,
            'sharpe': (retorno - taxa_livre_risco) / risco if risco > 0 else 0
        }
    
    def portfolio_min_variancia(self) -> Dict:
        """
        Portfólio de mínima variância (risco mínimo).
        """
        n = len(self.tickers)
        
        w = cp.Variable(n)
        objetivo = cp.quad_form(w, self.cov_matrix.values)
        
        restricoes = [
            cp.sum(w) == 1,
            w >= 0
        ]
        
        problema = cp.Problem(cp.Minimize(objetivo), restricoes)
        problema.solve(solver=cp.OSQP, verbose=False)
        
        pesos = w.value
        retorno = pesos @ self.retornos_medios.values
        risco = np.sqrt(objetivo.value)
        
        return {
            'pesos': {ticker: peso for ticker, peso in zip(self.tickers, pesos)},
            'retorno_esperado': retorno,
            'risco': risco,
            'sharpe': retorno / risco if risco > 0 else 0
        }
    
    def portfolio_risco_target(self, risco_target: float) -> Dict:
        """
        Maximiza retorno para um nível de risco target.
        
        Args:
            risco_target: Volatilidade anual desejada (ex: 0.20 para 20%)
        """
        n = len(self.tickers)
        
        w = cp.Variable(n)
        objetivo = w @ self.retornos_medios.values  # Maximiza retorno
        
        restricoes = [
            cp.quad_form(w, self.cov_matrix.values) <= risco_target ** 2,
            cp.sum(w) == 1,
            w >= 0
        ]
        
        problema = cp.Problem(cp.Maximize(objetivo), restricoes)
        
        try:
            problema.solve(solver=cp.OSQP, verbose=False)
            
            if problema.status == 'optimal':
                pesos = w.value
                retorno = objetivo.value
                risco = np.sqrt(pesos @ self.cov_matrix.values @ pesos)
                
                return {
                    'pesos': {ticker: peso for ticker, peso in zip(self.tickers, pesos)},
                    'retorno_esperado': retorno,
                    'risco': risco,
                    'sharpe': retorno / risco if risco > 0 else 0
                }
        except:
            pass
        
        return self.portfolio_max_sharpe()  # Fallback
    
    # ========== REBALANCEAMENTO ==========
    
    def simular_rebalanceamento(self, pesos: Dict[str, float], 
                                periodicidade: str = 'mensal',
                                anos: int = 1) -> pd.DataFrame:
        """
        Simula performance de um portfólio com rebalanceamento periódico.
        
        Args:
            pesos: Dicionário {ticker: peso}
            periodicidade: 'diario', 'mensal', 'trimestral', 'anual'
            anos: Horizonte de simulação
            
        Returns:
            DataFrame com evolução do portfólio
        """
        periodo_map = {
            'diario': 1,
            'mensal': 21,
            'trimestral': 63,
            'anual': 252
        }
        
        dias_rebal = periodo_map.get(periodicidade, 21)
        
        # Retornos futuros (últimos N anos dos dados)
        dias_simulacao = min(252 * anos, len(self.retornos))
        retornos_periodo = self.retornos.tail(dias_simulacao)
        
        # Inicializa
        valor_portfolio = 100  # Valor inicial normalizado
        valores = [valor_portfolio]
        pesos_array = np.array([pesos[ticker] for ticker in self.tickers])
        
        for dia in range(len(retornos_periodo)):
            # Retorno do dia
            ret_dia = retornos_periodo.iloc[dia][self.tickers].values
            retorno_portfolio = pesos_array @ ret_dia
            
            # Atualiza valor
            valor_portfolio *= (1 + retorno_portfolio)
            valores.append(valor_portfolio)
            
            # Rebalanceia se for o dia
            if (dia + 1) % dias_rebal == 0:
                # Mantém pesos originais (rebalanceamento perfeito)
                pass  # pesos_array já está fixo
        
        df_resultado = pd.DataFrame({
            'Valor': valores,
            'Retorno_Acum': (np.array(valores) / valores[0] - 1) * 100
        })
        
        return df_resultado
    
    # ========== DIVERSIFICAÇÃO ==========
    
    def indice_diversificacao(self, pesos: Dict[str, float]) -> float:
        """
        Calcula o Índice de Herfindahl (concentração).
        
        Valor de 1/n (totalmente diversificado) a 1 (concentrado).
        """
        pesos_array = np.array(list(pesos.values()))
        herfindahl = np.sum(pesos_array ** 2)
        return herfindahl
    
    def contribuicao_risco(self, pesos: Dict[str, float]) -> pd.DataFrame:
        """
        Calcula a contribuição marginal de risco de cada ativo.
        """
        pesos_array = np.array([pesos[ticker] for ticker in self.tickers])
        
        # Risco total do portfólio
        var_portfolio = pesos_array @ self.cov_matrix.values @ pesos_array
        vol_portfolio = np.sqrt(var_portfolio)
        
        # Contribuição marginal
        contrib_marginal = (self.cov_matrix.values @ pesos_array) / vol_portfolio
        contrib_total = pesos_array * contrib_marginal
        contrib_percentual = contrib_total / vol_portfolio
        
        df = pd.DataFrame({
            'Ticker': self.tickers,
            'Peso': [pesos[t] for t in self.tickers],
            'Contrib_Marginal': contrib_marginal,
            'Contrib_Total': contrib_total,
            'Contrib_%': contrib_percentual * 100
        })
        
        return df
