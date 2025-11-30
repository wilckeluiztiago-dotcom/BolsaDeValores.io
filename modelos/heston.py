"""
Modelo de Heston (Volatilidade Estocástica)

Implementa o modelo de Heston (1993) onde a volatilidade não é constante,
mas segue um processo estocástico correlacionado com o preço.

Sistema de EDEs:
    dS_t = μ·S_t·dt + √v_t·S_t·dW₁
    dv_t = κ·(θ - v_t)·dt + σ_v·√v_t·dW₂
    
    onde Corr(dW₁, dW₂) = ρ (efeito de alavancagem)

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from scipy.optimize import differential_evolution
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

class ModeloHeston:
    def __init__(self, parametros: Dict[str, float] = None):
        """
        Inicializa o modelo de Heston.
        
        Args:
            parametros:
                S0: Preço inicial
                v0: Variância inicial
                mu: Deriva (drift)
                kappa: Taxa de reversão à média da variância
                theta: Variância de longo prazo
                sigma_v: Vol da vol (volatilidade da variância)
                rho: Correlação entre movimentos de preço e variância
        """
        self.parametros = parametros or {}
        
    def calibrar(self, precos: np.ndarray, retornos: np.ndarray) -> Dict[str, float]:
        """
        Calibra os parâmetros do Heston via Differential Evolution.
        
        Usa método dos momentos + otimização para encontrar parâmetros
        que minimizam a diferença entre momentos simulados e empíricos.
        """
        S0 = precos[-1]
        
        # Estimação inicial via método dos momentos
        mu_emp = np.mean(retornos) * 252  # Anualizado
        var_retornos = np.var(retornos)
        v0_init = var_retornos * 252  # Variância anualizada
        
        # Volatilidade da volatilidade (rough estimate)
        janelas = 21
        vol_movel = pd.Series(retornos).rolling(janelas).std() * np.sqrt(252)
        vol_of_vol = vol_movel.std() if len(vol_movel) > 0 else 0.3
        
        # Função objetivo: minimiza diferença de momentos
        def objetivo(params):
            kappa, theta, sigma_v, rho = params
            v0 = v0_init
            
            if kappa <= 0 or theta <= 0 or sigma_v <= 0:
                return 1e10
            if not (-1 <= rho <= 1):
                return 1e10
            # Condição de Feller (garantir que variância não fica negativa)
            if 2 * kappa * theta <= sigma_v ** 2:
                return 1e10
                
            try:
                # Simula trajetórias rápidas
                params_temp = {
                    'S0': S0, 'v0': v0, 'mu': mu_emp,
                    'kappa': kappa, 'theta': theta,
                    'sigma_v': sigma_v, 'rho': rho
                }
                _, trajs = self._simular_numba(
                    params_temp, T=1.0, dt=1/252, num_cenarios=500
                )
                
                # Momentos simulados
                ret_sim = np.diff(np.log(trajs), axis=0).flatten()
                mu_sim = np.mean(ret_sim) * 252
                var_sim = np.var(ret_sim) * 252
                skew_sim = np.mean(((ret_sim - np.mean(ret_sim)) / np.std(ret_sim)) ** 3)
                
                # Momentos empíricos
                skew_emp = np.mean(((retornos - np.mean(retornos)) / np.std(retornos)) ** 3)
                
                # Erro
                erro = (
                    (mu_sim - mu_emp) ** 2 +
                    5 * (var_sim - var_retornos * 252) ** 2 +  # Mais peso na variância
                    (skew_sim - skew_emp) ** 2
                )
                return erro
            except:
                return 1e10
        
        # Otimização global
        print("Calibrando Heston (pode demorar 30-60s)...")
        bounds = [
            (0.1, 10.0),    # kappa: reversão à média
            (0.01, 2.0),    # theta: variância de longo prazo
            (0.01, 1.0),    # sigma_v: vol da vol
            (-0.9, 0.5)     # rho: correlação (geralmente negativa - efeito leverage)
        ]
        
        resultado = differential_evolution(
            objetivo, 
            bounds, 
            maxiter=50,  # Reduzido para velocidade
            popsize=10,
            seed=42,
            workers=1,
            polish=False
        )
        
        kappa, theta, sigma_v, rho = resultado.x
        
        self.parametros = {
            'S0': S0,
            'v0': v0_init,
            'mu': mu_emp,
            'kappa': kappa,
            'theta': theta,
            'sigma_v': sigma_v,
            'rho': rho
        }
        
        self.metricas = {
            'erro_calibracao': resultado.fun,
            'condicao_feller': 2 * kappa * theta / (sigma_v ** 2),  # Deve ser > 1
            'persistencia_vol': np.exp(-kappa)  # Meia-vida da volatilidade
        }
        
        print(f"Heston Calibrado - Cond. Feller: {self.metricas['condicao_feller']:.2f}")
        
        return self.parametros
    
    def simular(self, T: float, dt: float, num_cenarios: int) -> Tuple[np.ndarray, np.ndarray]:
        """Simula trajetórias com volatilidade estocástica."""
        return self._simular_numba(self.parametros, T, dt, num_cenarios)
    
    @staticmethod
    def _simular_numba(params: Dict, T: float, dt: float, num_cenarios: int):
        """
        Simulação Euler-Maruyama do sistema de EDEs de Heston.
        """
        S0 = params['S0']
        v0 = params['v0']
        mu = params['mu']
        kappa = params['kappa']
        theta = params['theta']
        sigma_v = params['sigma_v']
        rho = params['rho']
        
        N = int(T / dt)
        sqrt_dt = np.sqrt(dt)
        
        S = np.zeros((N + 1, num_cenarios))
        v = np.zeros((N + 1, num_cenarios))
        
        S[0, :] = S0
        v[0, :] = v0
        
        for t in range(N):
            # Brownian increments correlacionados
            Z1 = np.random.standard_normal(num_cenarios)
            Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.standard_normal(num_cenarios)
            
            # Variância (com truncamento para evitar valores negativos)
            v_atual = np.maximum(v[t, :], 1e-8)
            
            # Atualiza variância
            v[t + 1, :] = v_atual + kappa * (theta - v_atual) * dt + \
                          sigma_v * np.sqrt(v_atual) * Z2 * sqrt_dt
            v[t + 1, :] = np.maximum(v[t + 1, :], 0)  # Truncamento (absorbing boundary)
            
            # Atualiza preço
            S[t + 1, :] = S[t, :] * np.exp(
                (mu - 0.5 * v_atual) * dt + np.sqrt(v_atual) * Z1 * sqrt_dt
            )
        
        tempos = np.linspace(0, T, N + 1)
        return tempos, S


import pandas as pd  # Import necessário para calibração
