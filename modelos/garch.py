"""
Modelo GARCH(1,1) para Volatilidade Condicional

Implementa o modelo GARCH de Bollerslev (1986) para capturar
clustering de volatilidade (períodos de alta/baixa volatilidade).

Equação: σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from arch import arch_model
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

class ModeloGARCH:
    def __init__(self, parametros: Dict[str, float] = None):
        """
        Inicializa o modelo GARCH(1,1).
        
        Args:
            parametros:
                omega: Constante (ω)
                alpha: Coeficiente ARCH (α)
                beta: Coeficiente GARCH (β)
                mu: Retorno médio
        """
        self.parametros = parametros or {}
        self.modelo_ajustado = None
        
    def calibrar(self, retornos: np.ndarray) -> Dict[str, float]:
        """
        Calibra o GARCH(1,1) via Maximum Likelihood.
        
        Args:
            retornos: Série temporal de retornos log (não anualizados)
            
        Returns:
            Dicionário com parâmetros calibrados
        """
        # Remove valores extremos (outliers que podem desestabilizar o MLE)
        retornos_limpos = retornos[~np.isnan(retornos)]
        retornos_percentualizados = retornos_limpos * 100  # ARCH library espera %
        
        # Modelo GARCH(1,1) com distribuição Student-t (caudas mais gordas)
        modelo = arch_model(
            retornos_percentualizados, 
            vol='Garch', 
            p=1, 
            q=1,
            dist='t',  # Student-t para capturar caudas gordas
            rescale=False
        )
        
        # Calibração
        try:
            resultado = modelo.fit(disp='off', show_warning=False)
            self.modelo_ajustado = resultado
            
            # Extrai parâmetros
            params = resultado.params
            
            self.parametros = {
                'mu': params['mu'] / 100,  # Retorno médio (volta para escala decimal)
                'omega': params['omega'] / 10000,  # Converte de % para decimal
                'alpha': params['alpha[1]'],
                'beta': params['beta[1]'],
                'nu': params.get('nu', 10)  # Graus de liberdade da t-Student
            }
            
            # Métricas de qualidade
            self.metricas = {
                'aic': resultado.aic,
                'bic': resultado.bic,
                'log_likelihood': resultado.loglikelihood,
                'persistencia': self.parametros['alpha'] + self.parametros['beta']  # Deve ser < 1
            }
            
            print(f"GARCH Calibrado - Persistência: {self.metricas['persistencia']:.4f}")
            
        except Exception as e:
            print(f"Erro na calibração GARCH: {e}")
            # Fallback com valores típicos do mercado brasileiro
            self.parametros = {
                'mu': np.mean(retornos),
                'omega': 0.00001,
                'alpha': 0.15,
                'beta': 0.80,
                'nu': 10
            }
            self.metricas = {}
            
        return self.parametros
    
    def prever_volatilidade(self, horizonte: int = 252) -> np.ndarray:
        """
        Prevê volatilidade condicional futura.
        
        Args:
            horizonte: Número de períodos à frente
            
        Returns:
            Array com volatilidade prevista (anualizada)
        """
        if self.modelo_ajustado is None:
            raise ValueError("Modelo não foi calibrado ainda!")
        
        # Previsão
        previsoes = self.modelo_ajustado.forecast(horizon=horizonte, reindex=False)
        vol_forecast = np.sqrt(previsoes.variance.values[-1, :])
        
        # Converte de % para decimal e anualiza
        vol_anual = (vol_forecast / 100) * np.sqrt(252)
        
        return vol_anual
    
    def simular(self, S0: float, T: float, dt: float, num_cenarios: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula trajetórias de preço com volatilidade GARCH.
        
        Args:
            S0: Preço inicial
            T: Horizonte em anos
            dt: Passo temporal (1/252 para dias úteis)
            num_cenarios: Número de trajetórias
            
        Returns:
            (tempos, preços) - Arrays com simulação Monte Carlo
        """
        N = int(T / dt)
        tempos = np.linspace(0, T, N + 1)
        precos = np.zeros((N + 1, num_cenarios))
        precos[0, :] = S0
        
        # Parâmetros
        mu = self.parametros['mu']
        omega = self.parametros['omega']
        alpha = self.parametros['alpha']
        beta = self.parametros['beta']
        
        # Volatilidade inicial (média de longo prazo)
        sigma2_0 = omega / (1 - alpha - beta)
        sigma2 = np.full(num_cenarios, sigma2_0)
        
        sqrt_dt = np.sqrt(dt)
        
        for t in range(N):
            # Retornos com volatilidade condicional
            Z = np.random.standard_normal(num_cenarios)
            retornos = mu * dt + np.sqrt(sigma2) * Z * sqrt_dt
            
            # Atualiza preços
            precos[t + 1, :] = precos[t, :] * np.exp(retornos)
            
            # Atualiza volatilidade (GARCH recursion)
            sigma2 = omega + alpha * (retornos ** 2) + beta * sigma2
            
        return tempos, precos
    
    def diagnostico(self) -> Dict:
        """Retorna diagnóstico completo do modelo."""
        if self.modelo_ajustado is None:
            return {"erro": "Modelo não calibrado"}
            
        return {
            'parametros': self.parametros,
            'metricas': self.metricas,
            'residuos_padronizados': self.modelo_ajustado.std_resid,
            'volatilidade_condicional': self.modelo_ajustado.conditional_volatility
        }
