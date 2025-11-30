"""
Análises Estatísticas Avançadas para BolsaBrasileira

Implementa testes estatísticos, métricas de risco (VaR, CVaR)
e indicadores de performance (Sharpe, Sortino, etc).

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import jarque_bera, kstest, kurtosis, skew
from typing import Dict, Tuple

class AnalisadorEstatistico:
    def __init__(self, retornos: np.ndarray):
        """
        Args:
            retornos: Série temporal de retornos (log ou simples)
        """
        self.retornos = retornos[~np.isnan(retornos)]  # Remove NaN
        
    # ========== TESTES DE DISTRIBUIÇÃO ==========
    
    def teste_normalidade(self) -> Dict:
        """Testa se os retornos seguem distribuição normal."""
        # Jarque-Bera
        jb_stat, jb_pval = jarque_bera(self.retornos)
        
        # Kolmogorov-Smirnov vs. Normal
        ks_stat, ks_pval = kstest(
            self.retornos,
            lambda x: stats.norm.cdf(x, np.mean(self.retornos), np.std(self.retornos))
        )
        
        # Skewness e Kurtosis
        skewness = skew(self.retornos)
        kurt = kurtosis(self.retornos, fisher=True)  # Excess kurtosis
        
        return {
            'jarque_bera': {
                'estatistica': jb_stat,
                'p_valor': jb_pval,
                'rejeita_normalidade': jb_pval < 0.05
            },
            'kolmogorov_smirnov': {
                'estatistica': ks_stat,
                'p_valor': ks_pval,
                'rejeita_normalidade': ks_pval < 0.05
            },
            'momentos': {
                'skewness': skewness,
                'kurtosis_excess': kurt,
                'interpretacao': self._interpretar_momentos(skewness, kurt)
            }
        }
    
    def _interpretar_momentos(self, skew_val, kurt_val) -> str:
        """Interpreta skewness e kurtosis."""
        interp = []
        
        if abs(skew_val) > 0.5:
            direcao = "negativa" if skew_val < 0 else "positiva"
            interp.append(f"Assimetria {direcao} significativa")
        else:
            interp.append("Distribuição aproximadamente simétrica")
            
        if kurt_val > 3:
            interp.append(f"Caudas gordas (leptocúrtica), kurt={kurt_val:.2f}")
        elif kurt_val < -1:
            interp.append(f"Caudas finas (platicúrtica), kurt={kurt_val:.2f}")
        else:
            interp.append("Normalidade nas caudas")
            
        return "; ".join(interp)
    
    # ========== VALUE AT RISK (VaR) ==========
    
    def calcular_var(self, nivel_confianca: float = 0.95, metodo: str = 'historico') -> float:
        """
        Calcula Value at Risk.
        
        Args:
            nivel_confianca: Nível de confiança (ex: 0.95 para 95%)
            metodo: 'historico', 'parametrico' ou 'monte_carlo'
            
        Returns:
            VaR (valor positivo representa perda)
        """
        alpha = 1 - nivel_confianca
        
        if metodo == 'historico':
            # Quantil empírico
            var = -np.percentile(self.retornos, alpha * 100)
            
        elif metodo == 'parametrico':
            # Assume distribuição normal
            mu = np.mean(self.retornos)
            sigma = np.std(self.retornos)
            var = -(mu + sigma * stats.norm.ppf(alpha))
            
        elif metodo == 'monte_carlo':
            # Simulação (usa t-Student para caudas gordas)
            df = 5  # Graus de liberdade
            loc = np.mean(self.retornos)
            scale = np.std(self.retornos)
            simulados = stats.t.rvs(df, loc=loc, scale=scale, size=100000)
            var = -np.percentile(simulados, alpha * 100)
            
        else:
            raise ValueError(f"Método desconhecido: {metodo}")
            
        return var
    
    def calcular_cvar(self, nivel_confianca: float = 0.95) -> float:
        """
        Calcula Conditional VaR (Expected Shortfall).
        
        Média das perdas que excedem o VaR.
        """
        var = self.calcular_var(nivel_confianca, metodo='historico')
        # Retornos piores que o VaR
        perdas_extremas = self.retornos[self.retornos < -var]
        
        if len(perdas_extremas) == 0:
            return var  # Fallback
            
        cvar = -np.mean(perdas_extremas)
        return cvar
    
    # ========== MÉTRICAS DE PERFORMANCE ==========
    
    def sharpe_ratio(self, taxa_livre_risco: float = 0.0) -> float:
        """
        Calcula Índice de Sharpe (anualizado).
        
        Args:
            taxa_livre_risco: Taxa livre de risco anual (ex: 0.10 para 10%)
        """
        retorno_medio = np.mean(self.retornos) * 252  # Anualiza
        vol = np.std(self.retornos) * np.sqrt(252)
        
        if vol == 0:
            return 0
            
        sharpe = (retorno_medio - taxa_livre_risco) / vol
        return sharpe
    
    def sortino_ratio(self, taxa_livre_risco: float = 0.0) -> float:
        """
        Calcula Índice de Sortino (penaliza apenas downside risk).
        """
        retorno_medio = np.mean(self.retornos) * 252
        
        # Downside deviation (apenas retornos negativos)
        retornos_negativos = self.retornos[self.retornos < 0]
        if len(retornos_negativos) == 0:
            return np.inf  # Sem perdas!
            
        downside_dev = np.std(retornos_negativos) * np.sqrt(252)
        
        if downside_dev == 0:
            return 0
            
        sortino = (retorno_medio - taxa_livre_risco) / downside_dev
        return sortino
    
    def max_drawdown(self, precos: np.ndarray = None) -> Dict:
        """
        Calcula Maximum Drawdown.
        
        Args:
            precos: Série de preços. Se None, reconstrói de retornos.
        """
        if precos is None:
            precos = np.cumprod(1 + self.retornos)
            
        # Pico acumulado
        pico = np.maximum.accumulate(precos)
        drawdown = (precos - pico) / pico
        
        max_dd = np.min(drawdown)
        idx_max_dd = np.argmin(drawdown)
        
        # Duração
        idx_pico = np.argmax(precos[:idx_max_dd + 1])
        duracao = idx_max_dd - idx_pico
        
        return {
            'max_drawdown': max_dd,
            'drawdown_percentual': max_dd * 100,
            'indice_maximo': idx_max_dd,
            'duracao_dias': duracao
        }
    
    def calmar_ratio(self, precos: np.ndarray = None) -> float:
        """
        Calcula Calmar Ratio (retorno anualizado / max drawdown).
        """
        retorno_anual = np.mean(self.retornos) * 252
        mdd = abs(self.max_drawdown(precos)['max_drawdown'])
        
        if mdd == 0:
            return np.inf
            
        return retorno_anual / mdd
    
    # ========== CORRELAÇÃO E AUTOCORRELAÇÃO ==========
    
    def autocorrelacao(self, lags: int = 21) -> np.ndarray:
        """Calcula autocorrelação para diferentes lags."""
        acf = np.array([
            np.corrcoef(self.retornos[:-lag], self.retornos[lag:])[0, 1] if lag > 0 else 1.0
            for lag in range(lags + 1)
        ])
        return acf
    
    def teste_ljung_box(self, lags: int = 21) -> Dict:
        """
        Teste de Ljung-Box para autocorrelação.
        
        H0: Não há autocorrelação significativa
        """
        from statsmodels.stats.diagnostic import acorr_ljungbox
        
        resultado = acorr_ljungbox(self.retornos, lags=[lags], return_df=False)
        
        return {
            'estatistica': resultado[0][0],
            'p_valor': resultado[1][0],
            'rejeita_independencia': resultado[1][0] < 0.05
        }
    
    # ========== RELATÓRIO COMPLETO ==========
    
    def relatorio_completo(self, precos: np.ndarray = None, 
                          taxa_livre_risco: float = 0.10) -> Dict:
        """Gera relatório estatístico completo."""
        
        return {
            'descritivas': {
                'media_diaria': np.mean(self.retornos),
                'media_anual': np.mean(self.retornos) * 252,
                'volatilidade_diaria': np.std(self.retornos),
                'volatilidade_anual': np.std(self.retornos) * np.sqrt(252),
                'min': np.min(self.retornos),
                'max': np.max(self.retornos)
            },
            'normalidade': self.teste_normalidade(),
            'risco': {
                'var_95_historico': self.calcular_var(0.95, 'historico'),
                'var_95_parametrico': self.calcular_var(0.95, 'parametrico'),
                'cvar_95': self.calcular_cvar(0.95),
                'var_99': self.calcular_var(0.99, 'historico')
            },
            'performance': {
                'sharpe_ratio': self.sharpe_ratio(taxa_livre_risco),
                'sortino_ratio': self.sortino_ratio(taxa_livre_risco),
                'calmar_ratio': self.calmar_ratio(precos) if precos is not None else None,
                'max_drawdown': self.max_drawdown(precos) if precos is not None else None
            }
        }
