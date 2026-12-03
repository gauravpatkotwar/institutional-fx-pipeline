"""
Reinforcement Learning Trading Environment
===========================================
Gymnasium-compatible FX trading environment for RL agents:
- Realistic execution (slippage, commission, latency)
- Risk management (position limits, drawdown controls)
- Multi-asset support
- Custom reward functions (Sharpe, Sortino, Calmar, PnL)
- Domain randomization for robustness
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
from abc import ABC, abstractmethod
import gymnasium as gym
from gymnasium import spaces
import warnings
warnings.filterwarnings("ignore")


@dataclass
class TradingEnvConfig:
    """Trading environment configuration."""
    # Data
    symbols: List[str] = field(default_factory=lambda: ["EUR/USD"])
    lookback_window: int = 100
    feature_columns: List[str] = None
    
    # Trading
    initial_cash: float = 100000.0
    base_currency: str = "USD"
    leverage: float = 30.0
    max_position_pct: float = 0.95  # Max 95% margin usage
    
    # Costs
    commission_per_lot: float = 7.0  # $7 per round turn
    slippage_pips: float = 0.5
    spread_pips: float = 1.0
    
    # Risk
    max_drawdown_pct: float = 0.15  # 15% max DD
    max_daily_loss_pct: float = 0.05  # 5% daily loss limit
    position_limit_lots: float = 10.0
    
    # Episode
    max_steps: int = 1000
    episode_length: Optional[int] = None  # None = full data
    
    # Reward
    reward_function: str = "sharpe"  # sharpe, sortino, calmar, pnl, log_return
    risk_free_rate: float = 0.02
    
    # Domain randomization
    randomize_spread: bool = False
    randomize_slippage: bool = False
    randomize_commission: bool = False
    spread_range: Tuple[float, float] = (0.5, 2.0)
    slippage_range: Tuple[float, float] = (0.1, 1.0)
    commission_range: Tuple[float, float] = (5.0, 10.0)


class RewardFunction(ABC):
    """Base reward function."""
    
    @abstractmethod
    def calculate(self, env: "FXTradingEnv") -> float:
        pass


class SharpeReward(RewardFunction):
    """Sharpe ratio based reward."""
    
    def __init__(self, window: int = 100, risk_free: float = 0.0):
        self.window = window
        self.risk_free = risk_free
    
    def calculate(self, env: "FXTradingEnv") -> float:
        if len(env.returns_history) < 2:
            return 0.0
        
        recent_returns = env.returns_history[-self.window:]
        if np.std(recent_returns) == 0:
            return 0.0
        
        excess = np.mean(recent_returns) - self.risk_free / 252
        return excess / np.std(recent_returns) * np.sqrt(252)


class SortinoReward(RewardFunction):
    """Sortino ratio based reward."""
    
    def __init__(self, window: int = 100, risk_free: float = 0.0):
        self.window = window
        self.risk_free = risk_free
    
    def calculate(self, env: "FXTradingEnv") -> float:
        if len(env.returns_history) < 2:
            return 0.0
        
        recent_returns = np.array(env.returns_history[-self.window:])
        downside = recent_returns[recent_returns < 0]
        
        if len(downside) == 0 or np.std(downside) == 0:
            return 0.0
        
        excess = np.mean(recent_returns) - self.risk_free / 252
        return excess / np.std(downside) * np.sqrt(252)


class PnLReward(RewardFunction):
    """Simple PnL reward."""
    
    def __init__(self, scale: float = 1.0):
        self.scale = scale
    
    def calculate(self, env: "FXTradingEnv") -> float:
        return env.current_pnl * self.scale


class LogReturnReward(RewardFunction):
    """Log return reward (penalizes large drawdowns)."""
    
    def calculate(self, env: "FXTradingEnv") -> float:
        if len(env.equity_curve) < 2:
            return 0.0
        equity = np.array(env.equity_curve)
        log_ret = np.log(equity[-1] / equity[-2])
        return log_ret * 10000  # Scale


class FXTradingEnv(gym.Env):
    """
    FX Trading Environment for Reinforcement Learning.
    
    Observation space: (lookback_window, n_features + n_positions + account_state)
    Action space: Continuous [-1, 1] per symbol (target position as % of equity)
    """
    
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    def __init__(
        self,
        data: Dict[str, pd.DataFrame],
        config: TradingEnvConfig = None
    ):
        super().__init__()
        
        self.data = data
        self.config = config or TradingEnvConfig()
        self.symbols = self.config.symbols
        self.n_symbols = len(self.symbols)
        
        # Validate data
        for sym in self.symbols:
            if sym not in data:
                raise ValueError(f"Missing data for {sym}")
        
        # Determine episode length
        min_len = min(len(data[sym]) for sym in self.symbols)
        self.max_steps = min(self.config.max_steps, min_len - self.config.lookback_window - 1)
        if self.config.episode_length:
            self.max_steps = min(self.max_steps, self.config.episode_length)
        
        # Feature columns
        if self.config.feature_columns is None:
            # Use all numeric columns except datetime, targets
            sample_df = data[self.symbols[0]]
            exclude = {"datetime", "pair", "target", "tb_label", "tb_barrier", "tb_holding"}
            self.feature_columns = [c for c in sample_df.select_dtypes(include=[np.number]).columns if c not in exclude]
        else:
            self.feature_columns = self.config.feature_columns
        
        self.n_features = len(self.feature_columns)
        
        # Domain randomization
        self._randomize_costs()
        
        # State variables
        self.current_step = 0
        self.cash = self.config.initial_cash
        self.positions = {sym: 0.0 for sym in self.symbols}
        self.entry_prices = {sym: 0.0 for sym in self.symbols}
        self.equity_curve = [self.config.initial_cash]
        self.returns_history = []
        self.trades_history = []
        self.current_pnl = 0.0
        self.daily_pnl = 0.0
        self.daily_start_equity = self.config.initial_cash
        self.max_equity = self.config.initial_cash
        self.max_drawdown = 0.0
        
        # Observation space: (lookback, n_features + n_positions + 3)
        # Features + positions + [cash_pct, margin_pct, drawdown]
        obs_dim = self.n_features + self.n_symbols + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.config.lookback_window, obs_dim),
            dtype=np.float32
        )
        
        # Action space: target position per symbol [-1, 1] (as fraction of equity)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.n_symbols,),
            dtype=np.float32
        )
        
        # Reward function
        self.reward_fn = self._get_reward_function()
        
        # Pre-compute price arrays for speed
        self._prepare_data()
    
    def _randomize_costs(self):
        """Apply domain randomization to costs."""
        if self.config.randomize_spread:
            self.config.spread_pips = np.random.uniform(*self.config.spread_range)
        if self.config.randomize_slippage:
            self.config.slippage_pips = np.random.uniform(*self.config.slippage_range)
        if self.config.randomize_commission:
            self.config.commission_per_lot = np.random.uniform(*self.config.commission_range)
    
    def _get_reward_function(self) -> RewardFunction:
        if self.config.reward_function == "sharpe":
            return SharpeReward(risk_free=self.config.risk_free_rate)
        elif self.config.reward_function == "sortino":
            return SortinoReward(risk_free=self.config.risk_free_rate)
        elif self.config.reward_function == "pnl":
            return PnLReward()
        elif self.config.reward_function == "log_return":
            return LogReturnReward()
        else:
            return SharpeReward()
    
    def _prepare_data(self):
        """Prepare aligned data arrays."""
        self.price_data = {}
        self.feature_data = {}
        
        for sym in self.symbols:
            df = self.data[sym].copy()
            df = df.sort_values("datetime").reset_index(drop=True)
            
            # Prices
            self.price_data[sym] = {
                "open": df["open"].values,
                "high": df["high"].values,
                "low": df["low"].values,
                "close": df["close"].values,
                "bid_close": df.get("bid_close", df["close"]).values,
                "ask_close": df.get("ask_close", df["close"]).values,
            }
            
            # Features
            feat_cols = [c for c in self.feature_columns if c in df.columns]
            self.feature_data[sym] = df[feat_cols].values
        
        # Align all symbols to same length (minimum)
        min_len = min(len(self.price_data[sym]["close"]) for sym in self.symbols)
        for sym in self.symbols:
            for k in self.price_data[sym]:
                self.price_data[sym][k] = self.price_data[sym][k][:min_len]
            self.feature_data[sym] = self.feature_data[sym][:min_len]
        
        self.data_length = min_len
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation: lookback window of features + account state."""
        start = self.current_step
        end = start + self.config.lookback_window
        
        obs = np.zeros((self.config.lookback_window, self.n_features + self.n_symbols + 3), dtype=np.float32)
        
        for i, sym in enumerate(self.symbols):
            # Features
            feat = self.feature_data[sym][start:end]
            obs[:, i * (self.n_features // self.n_symbols):(i + 1) * (self.n_features // self.n_symbols)] = feat
        
        # Account state (same for all timesteps in window)
        total_equity = self.equity_curve[-1]
        margin_used = self._get_margin_used()
        
        for t in range(self.config.lookback_window):
            # Positions as % of equity
            for i, sym in enumerate(self.symbols):
                pos_value = self.positions[sym] * self._get_current_price(sym)
                obs[t, self.n_features + i] = pos_value / total_equity if total_equity > 0 else 0
            
            obs[t, self.n_features + self.n_symbols] = self.cash / total_equity if total_equity > 0 else 0
            obs[t, self.n_features + self.n_symbols + 1] = margin_used / total_equity if total_equity > 0 else 0
            obs[t, self.n_features + self.n_symbols + 2] = self.max_drawdown
        
        # Normalize features (simple z-score per feature)
        for j in range(self.n_features):
            col = obs[:, j]
            if np.std(col) > 0:
                obs[:, j] = (col - np.mean(col)) / (np.std(col) + 1e-8)
        
        return obs
    
    def _get_current_price(self, symbol: str) -> float:
        idx = self.current_step + self.config.lookback_window - 1
        return self.price_data[symbol]["close"][idx]
    
    def _get_bid_ask(self, symbol: str) -> Tuple[float, float]:
        idx = self.current_step + self.config.lookback_window - 1
        bid = self.price_data[symbol]["bid_close"][idx]
        ask = self.price_data[symbol]["ask_close"][idx]
        return bid, ask
    
    def _get_margin_used(self) -> float:
        margin = 0.0
        for sym in self.symbols:
            if self.positions[sym] != 0:
                price = self._get_current_price(sym)
                notional = abs(self.positions[sym]) * price
                margin += notional / self.config.leverage
        return margin
    
    def _pip_size(self, symbol: str) -> float:
        return 0.01 if "JPY" in symbol else 0.0001
    
    def _execute_trade(self, symbol: str, target_position: float) -> Dict:
        """Execute trade to reach target position."""
        current_pos = self.positions[symbol]
        price = self._get_current_price(symbol)
        bid, ask = self._get_bid_ask(symbol)
        
        # Calculate target quantity (in units, 1 lot = 100000)
        equity = self.equity_curve[-1]
        target_notional = target_position * equity
        target_qty = target_notional / price
        
        # Difference
        delta_qty = target_qty - current_pos
        
        if abs(delta_qty) < 1000:  # Minimum 1000 units (0.01 lot)
            return {"executed": False, "delta": 0, "cost": 0}
        
        # Determine side
        side = "buy" if delta_qty > 0 else "sell"
        exec_price = ask if side == "buy" else bid
        
        # Slippage
        pip = self._pip_size(symbol)
        slippage = self.config.slippage_pips * pip
        if side == "buy":
            exec_price += slippage
        else:
            exec_price -= slippage
        
        # Commission
        lots = abs(delta_qty) / 100000
        commission = lots * self.config.commission_per_lot
        
        # Check margin
        new_margin = self._get_margin_used()
        new_notional = abs(target_qty) * price
        new_margin += new_notional / self.config.leverage
        
        if new_margin > equity * self.config.max_position_pct:
            # Reduce position to fit margin
            max_notional = (equity * self.config.max_position_pct - (new_margin - new_notional)) * self.config.leverage
            target_qty = np.sign(target_qty) * max_notional / price
            delta_qty = target_qty - current_pos
            if abs(delta_qty) < 1000:
                return {"executed": False, "delta": 0, "cost": 0}
            lots = abs(delta_qty) / 100000
            commission = lots * self.config.commission_per_lot
        
        # Check position limit
        if abs(target_qty) > self.config.position_limit_lots * 100000:
            target_qty = np.sign(target_qty) * self.config.position_limit_lots * 100000
            delta_qty = target_qty - current_pos
        
        # Execute
        trade_cost = commission
        if side == "buy":
            self.cash -= exec_price * delta_qty + commission
        else:
            self.cash += exec_price * abs(delta_qty) - commission
        
        # Update position
        old_entry = self.entry_prices[symbol]
        new_qty = current_pos + delta_qty
        
        if current_pos == 0:
            self.entry_prices[symbol] = exec_price
        elif np.sign(current_pos) == np.sign(new_qty):
            # Same direction - average entry
            self.entry_prices[symbol] = (current_pos * old_entry + delta_qty * exec_price) / new_qty
        else:
            # Reversal or reduction
            if abs(new_qty) < abs(current_pos):
                # Reducing - realize PnL
                realized = (exec_price - old_entry) * np.sign(current_pos) * min(abs(delta_qty), abs(current_pos))
                self.current_pnl += realized - commission
                self.trades_history.append({
                    "step": self.current_step,
                    "symbol": symbol,
                    "side": side,
                    "qty": abs(delta_qty),
                    "price": exec_price,
                    "pnl": realized - commission
                })
            if new_qty != 0:
                self.entry_prices[symbol] = exec_price
            else:
                self.entry_prices[symbol] = 0.0
        
        self.positions[symbol] = new_qty
        
        return {"executed": True, "delta": delta_qty, "price": exec_price, "cost": trade_cost}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one trading step."""
        # Clip actions
        action = np.clip(action, -1.0, 1.0)
        
        # Execute trades for each symbol
        trade_info = {}
        total_cost = 0
        for i, sym in enumerate(self.symbols):
            result = self._execute_trade(sym, action[i])
            trade_info[sym] = result
            total_cost += result.get("cost", 0)
        
        # Mark to market
        prev_equity = self.equity_curve[-1]
        equity = self.cash
        for sym in self.symbols:
            if self.positions[sym] != 0:
                price = self._get_current_price(sym)
                equity += self.positions[sym] * price
        
        # Calculate returns
        ret = (equity - prev_equity) / prev_equity if prev_equity > 0 else 0
        self.returns_history.append(ret)
        self.equity_curve.append(equity)
        
        # Update drawdown
        self.max_equity = max(self.max_equity, equity)
        dd = (self.max_equity - equity) / self.max_equity if self.max_equity > 0 else 0
        self.max_drawdown = max(self.max_drawdown, dd)
        
        # Daily PnL tracking
        self.daily_pnl = equity - self.daily_start_equity
        
        # Check termination conditions
        terminated = False
        truncated = False
        
        # Max drawdown
        if dd > self.config.max_drawdown_pct:
            terminated = True
        
        # Daily loss limit
        if self.daily_pnl < -self.config.max_daily_loss_pct * self.daily_start_equity:
            terminated = True
        
        # Margin call
        margin_used = self._get_margin_used()
        if margin_used > equity * self.config.max_position_pct:
            terminated = True
        
        # Max steps
        self.current_step += 1
        if self.current_step >= self.max_steps:
            truncated = True
        
        # Reset daily at midnight (simplified - every 1440 1-min bars)
        if self.current_step % 1440 == 0:
            self.daily_start_equity = equity
            self.daily_pnl = 0
        
        # Calculate reward
        reward = self.reward_fn.calculate(self)
        
        # Penalize excessive trading
        reward -= total_cost / prev_equity * 100 if prev_equity > 0 else 0
        
        # Next observation
        obs = self._get_observation()
        
        info = {
            "equity": equity,
            "cash": self.cash,
            "positions": self.positions.copy(),
            "margin_used": margin_used,
            "drawdown": dd,
            "max_drawdown": self.max_drawdown,
            "daily_pnl": self.daily_pnl,
            "step": self.current_step,
            "trades": trade_info,
            "total_cost": total_cost
        }
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, seed: int = None, options: Dict = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment."""
        super().reset(seed=seed)
        
        # Randomize starting point
        max_start = self.data_length - self.config.lookback_window - self.max_steps
        if max_start > 0:
            self.current_step = np.random.randint(0, max_start)
        else:
            self.current_step = 0
        
        # Reset state
        self.cash = self.config.initial_cash
        self.positions = {sym: 0.0 for sym in self.symbols}
        self.entry_prices = {sym: 0.0 for sym in self.symbols}
        self.equity_curve = [self.config.initial_cash]
        self.returns_history = []
        self.trades_history = []
        self.current_pnl = 0.0
        self.daily_pnl = 0.0
        self.daily_start_equity = self.config.initial_cash
        self.max_equity = self.config.initial_cash
        self.max_drawdown = 0.0
        
        # Re-randomize costs
        self._randomize_costs()
        
        obs = self._get_observation()
        info = {"equity": self.config.initial_cash, "step": 0}
        
        return obs, info
    
    def render(self, mode: str = "human"):
        """Render environment state."""
        if mode == "human":
            equity = self.equity_curve[-1]
            print(f"Step: {self.current_step} | Equity: ${equity:,.2f} | DD: {self.max_drawdown*100:.2f}% | "
                  f"Positions: {self.positions} | Cash: ${self.cash:,.2f}")
    
    def close(self):
        pass
    
    def get_performance_stats(self) -> Dict:
        """Get detailed performance statistics."""
        equity = np.array(self.equity_curve)
        returns = np.array(self.returns_history)
        
        if len(returns) < 2:
            return {}
        
        total_return = (equity[-1] / equity[0] - 1) * 100
        sharpe = np.sqrt(252) * np.mean(returns) / (np.std(returns) + 1e-8)
        
        downside = returns[returns < 0]
        sortino = np.sqrt(252) * np.mean(returns) / (np.std(downside) + 1e-8) if len(downside) > 0 else 0
        
        # Max drawdown
        peak = np.maximum.accumulate(equity)
        dd = (equity - peak) / peak
        max_dd = np.min(dd) * 100
        
        # Trade stats
        n_trades = len(self.trades_history)
        if n_trades > 0:
            trade_pnls = [t["pnl"] for t in self.trades_history]
            win_rate = sum(1 for p in trade_pnls if p > 0) / n_trades * 100
            avg_win = np.mean([p for p in trade_pnls if p > 0]) if any(p > 0 for p in trade_pnls) else 0
            avg_loss = np.mean([p for p in trade_pnls if p < 0]) if any(p < 0 for p in trade_pnls) else 0
            profit_factor = sum(p for p in trade_pnls if p > 0) / abs(sum(p for p in trade_pnls if p < 0)) if any(p < 0 for p in trade_pnls) else np.inf
        else:
            win_rate = avg_win = avg_loss = profit_factor = 0
        
        return {
            "total_return_pct": total_return,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown_pct": max_dd,
            "n_trades": n_trades,
            "win_rate_pct": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "final_equity": equity[-1],
            "returns": returns,
            "equity_curve": equity
        }


def make_env(data: Dict[str, pd.DataFrame], config: TradingEnvConfig = None) -> gym.Env:
    """Factory function for creating vectorized environments."""
    return FXTradingEnv(data, config)


# Example usage
if __name__ == "__main__":
    # Create sample data
    np.random.seed(42)
    n = 5000
    dates = pd.date_range("2024-01-01", periods=n, freq="1min")
    price = 1.0800 + np.cumsum(np.random.randn(n) * 0.0001)
    
    df = pd.DataFrame({
        "datetime": dates,
        "open": price,
        "high": price + np.abs(np.random.randn(n) * 0.00005),
        "low": price - np.abs(np.random.randn(n) * 0.00005),
        "close": price,
        "volume": np.random.randint(100, 1000, n),
        "bid_close": price - 0.00005,
        "ask_close": price + 0.00005,
        "rsi_14": 50 + np.random.randn(n) * 10,
        "macd": np.random.randn(n) * 0.0001,
        "bb_width": 0.001 + np.abs(np.random.randn(n) * 0.0002),
        "atr_14": 0.0005 + np.abs(np.random.randn(n) * 0.0001),
    })
    
    data = {"EUR/USD": df}
    
    config = TradingEnvConfig(
        symbols=["EUR/USD"],
        lookback_window=50,
        max_steps=1000,
        reward_function="sharpe",
        randomize_spread=True,
        randomize_slippage=True
    )
    
    env = FXTradingEnv(data, config)
    
    # Test environment
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # Random policy
    for _ in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        if terminated or truncated:
            break
    
    stats = env.get_performance_stats()
    print(f"\nPerformance: {stats}")