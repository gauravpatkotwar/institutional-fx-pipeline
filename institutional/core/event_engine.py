"""
Event-Driven Backtest Engine (NautilusTrader-style)
====================================================
Lightweight event-driven framework for realistic FX backtesting with:
- Tick/bar event processing
- Order book simulation
- Latency modeling
- Slippage & commission
- Identical backtest/live code path
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Callable, Dict, List, Optional, Any, Protocol
import numpy as np
import pandas as pd
import polars as pl


class EventType(Enum):
    TICK = "tick"
    BAR = "bar"
    ORDER = "order"
    FILL = "fill"
    SIGNAL = "signal"
    RISK = "risk"
    SESSION_START = "session_start"
    SESSION_END = "session_end"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class TimeInForce(Enum):
    GTC = "gtc"          # Good Till Cancelled
    IOC = "ioc"          # Immediate Or Cancel
    FOK = "fok"          # Fill Or Kill
    GTD = "gtd"          # Good Till Date


@dataclass
class Event:
    event_type: EventType
    timestamp: datetime
    payload: Dict[str, Any]
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str = ""


@dataclass
class TickEvent(Event):
    def __init__(self, timestamp: datetime, symbol: str, bid: float, ask: float, volume: float, source_id: str = ""):
        super().__init__(
            event_type=EventType.TICK,
            timestamp=timestamp,
            payload={"symbol": symbol, "bid": bid, "ask": ask, "mid": (bid + ask) / 2, "volume": volume, "spread": ask - bid},
            source_id=source_id
        )


@dataclass
class BarEvent(Event):
    def __init__(self, timestamp: datetime, symbol: str, open_: float, high: float, low: float, close: float, volume: float, bid_open: float = None, bid_high: float = None, bid_low: float = None, bid_close: float = None, ask_open: float = None, ask_high: float = None, ask_low: float = None, ask_close: float = None, source_id: str = ""):
        payload = {"symbol": symbol, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
        if bid_open is not None:
            payload.update({"bid_open": bid_open, "bid_high": bid_high, "bid_low": bid_low, "bid_close": bid_close,
                           "ask_open": ask_open, "ask_high": ask_high, "ask_low": ask_low, "ask_close": ask_close,
                           "spread_pips": (ask_close - bid_close) / (0.01 if "JPY" in symbol else 0.0001)})
        super().__init__(event_type=EventType.BAR, timestamp=timestamp, payload=payload, source_id=source_id)


@dataclass
class Order:
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: Optional[float] = None
    stop_price: Optional[float] = None
    time_in_force: TimeInForce = TimeInForce.GTC
    client_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    strategy_id: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    status: OrderStatus = OrderStatus.PENDING
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0
    commission: float = 0.0
    tags: Dict[str, Any] = field(default_factory=dict)

    def is_complete(self) -> bool:
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED)


@dataclass
class Fill:
    order_id: str
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    commission: float
    timestamp: datetime
    fill_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    liquidity: str = "taker"  # maker/taker


@dataclass
class SignalEvent(Event):
    def __init__(self, timestamp: datetime, symbol: str, signal: float, strength: float, strategy_id: str, metadata: Dict = None, source_id: str = ""):
        super().__init__(
            event_type=EventType.SIGNAL,
            timestamp=timestamp,
            payload={"symbol": symbol, "signal": signal, "strength": strength, "strategy_id": strategy_id, "metadata": metadata or {}},
            source_id=source_id
        )


class EventBus:
    """Central event bus for pub/sub pattern."""
    
    def __init__(self):
        self._subscribers: Dict[EventType, List[Callable[[Event], None]]] = defaultdict(list)
        self._all_subscribers: List[Callable[[Event], None]] = []
    
    def subscribe(self, event_type: EventType, handler: Callable[[Event], None]):
        self._subscribers[event_type].append(handler)
    
    def subscribe_all(self, handler: Callable[[Event], None]):
        self._all_subscribers.append(handler)
    
    def publish(self, event: Event):
        for handler in self._subscribers.get(event.event_type, []):
            try:
                handler(event)
            except Exception as e:
                print(f"Handler error for {event.event_type}: {e}")
        for handler in self._all_subscribers:
            try:
                handler(event)
            except Exception as e:
                print(f"Global handler error: {e}")


class SlippageModel(Protocol):
    def calculate(self, order: Order, market_bid: float, market_ask: float, volume: float) -> float:
        ...


class FixedSlippage:
    def __init__(self, pips: float = 0.5):
        self.pips = pips
    
    def calculate(self, order: Order, market_bid: float, market_ask: float, volume: float) -> float:
        pip_size = 0.01 if "JPY" in order.symbol else 0.0001
        return self.pips * pip_size


class VolumeWeightedSlippage:
    def __init__(self, base_pips: float = 0.2, volume_factor: float = 0.1):
        self.base_pips = base_pips
        self.volume_factor = volume_factor
    
    def calculate(self, order: Order, market_bid: float, market_ask: float, volume: float) -> float:
        pip_size = 0.01 if "JPY" in order.symbol else 0.0001
        # Simplified: slippage increases with order size relative to typical volume
        typical_volume = 100000  # 1 standard lot
        vol_ratio = min(order.quantity / typical_volume, 10.0)
        return (self.base_pips + self.volume_factor * vol_ratio) * pip_size


class CommissionModel(Protocol):
    def calculate(self, order: Order, fill_price: float, quantity: float) -> float:
        ...


class PerLotCommission:
    def __init__(self, per_lot: float = 7.0):  # $7 per round turn per lot
        self.per_lot = per_lot
    
    def calculate(self, order: Order, fill_price: float, quantity: float) -> float:
        lots = quantity / 100000
        return self.per_lot * lots


class PercentageCommission:
    def __init__(self, rate: float = 0.00005):  # 0.5 bps
        self.rate = rate
    
    def calculate(self, order: Order, fill_price: float, quantity: float) -> float:
        notional = fill_price * quantity
        return notional * self.rate


class OrderBook:
    """Simplified limit order book for simulation."""
    
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bid_price: float = 0.0
        self.ask_price: float = 0.0
        self.bid_volume: float = 0.0
        self.ask_volume: float = 0.0
        self.last_update: datetime = datetime.now()
    
    def update(self, bid: float, ask: float, bid_vol: float = 100000, ask_vol: float = 100000):
        self.bid_price = bid
        self.ask_price = ask
        self.bid_volume = bid_vol
        self.ask_volume = ask_vol
        self.last_update = datetime.now()
    
    def get_market_price(self, side: OrderSide) -> float:
        return self.ask_price if side == OrderSide.BUY else self.bid_price
    
    def get_spread(self) -> float:
        return self.ask_price - self.bid_price


class LatencyModel:
    """Simulate network and processing latency."""
    
    def __init__(self, base_ms: float = 5.0, jitter_ms: float = 2.0):
        self.base_ms = base_ms
        self.jitter_ms = jitter_ms
    
    def sample(self) -> timedelta:
        latency_ms = self.base_ms + np.random.exponential(self.jitter_ms)
        return timedelta(milliseconds=latency_ms)


class ExecutionEngine:
    """Core execution engine with realistic fill simulation."""
    
    def __init__(
        self,
        slippage_model: SlippageModel,
        commission_model: CommissionModel,
        latency_model: Optional[LatencyModel] = None,
        min_fill_size: float = 1000,  # minimum fill size
        max_slippage_pips: float = 5.0
    ):
        self.slippage_model = slippage_model
        self.commission_model = commission_model
        self.latency_model = latency_model or LatencyModel()
        self.min_fill_size = min_fill_size
        self.max_slippage_pips = max_slippage_pips
        self.order_books: Dict[str, OrderBook] = {}
        self.pending_orders: Dict[str, Order] = {}
        self.fills: List[Fill] = []
        self.event_bus = EventBus()
    
    def update_market(self, event: TickEvent | BarEvent):
        symbol = event.payload["symbol"]
        if symbol not in self.order_books:
            self.order_books[symbol] = OrderBook(symbol)
        
        ob = self.order_books[symbol]
        if isinstance(event, TickEvent):
            ob.update(event.payload["bid"], event.payload["ask"])
        else:  # BarEvent
            bid = event.payload.get("bid_close", event.payload["close"])
            ask = event.payload.get("ask_close", event.payload["close"])
            ob.update(bid, ask)
        
        self._process_pending_orders(event.timestamp)
    
    def submit_order(self, order: Order):
        order.status = OrderStatus.SUBMITTED
        self.pending_orders[order.client_id] = order
        
        # Immediate latency
        latency = self.latency_model.sample()
        # In real engine, would schedule for future processing
        self._try_fill(order, datetime.now() + latency)
    
    def cancel_order(self, client_id: str):
        if client_id in self.pending_orders:
            order = self.pending_orders[client_id]
            order.status = OrderStatus.CANCELLED
            del self.pending_orders[client_id]
    
    def _process_pending_orders(self, current_time: datetime):
        to_remove = []
        for client_id, order in self.pending_orders.items():
            if self._try_fill(order, current_time):
                to_remove.append(client_id)
        
        for client_id in to_remove:
            del self.pending_orders[client_id]
    
    def _try_fill(self, order: Order, current_time: datetime) -> bool:
        if order.symbol not in self.order_books:
            return False
        
        ob = self.order_books[order.symbol]
        market_price = ob.get_market_price(order.side)
        
        # Check if limit price is met
        if order.order_type == OrderType.LIMIT:
            if order.side == OrderSide.BUY and order.price < market_price:
                return False
            if order.side == OrderSide.SELL and order.price > market_price:
                return False
        
        # Calculate fill price with slippage
        slippage = self.slippage_model.calculate(order, ob.bid_price, ob.ask_price, ob.bid_volume + ob.ask_volume)
        pip_size = 0.01 if "JPY" in order.symbol else 0.0001
        max_slippage = self.max_slippage_pips * pip_size
        slippage = min(slippage, max_slippage)
        
        if order.side == OrderSide.BUY:
            fill_price = market_price + slippage
        else:
            fill_price = market_price - slippage
        
        # Check available liquidity
        available_volume = ob.ask_volume if order.side == OrderSide.BUY else ob.bid_volume
        fill_qty = min(order.quantity - order.filled_qty, available_volume)
        
        if fill_qty < self.min_fill_size:
            return False
        
        commission = self.commission_model.calculate(order, fill_price, fill_qty)
        
        # Update order
        order.filled_qty += fill_qty
        order.avg_fill_price = ((order.avg_fill_price * (order.filled_qty - fill_qty)) + (fill_price * fill_qty)) / order.filled_qty
        order.commission += commission
        
        # Create fill
        fill = Fill(
            order_id=order.client_id,
            symbol=order.symbol,
            side=order.side,
            quantity=fill_qty,
            price=fill_price,
            commission=commission,
            timestamp=current_time,
            liquidity="taker"
        )
        self.fills.append(fill)
        
        # Update order status
        if order.filled_qty >= order.quantity:
            order.status = OrderStatus.FILLED
        else:
            order.status = OrderStatus.PARTIAL
        
        # Publish fill event
        fill_event = Event(
            event_type=EventType.FILL,
            timestamp=current_time,
            payload={"fill": fill, "order": order},
            source_id="execution_engine"
        )
        self.event_bus.publish(fill_event)
        
        return True


class Portfolio:
    """Portfolio state management."""
    
    def __init__(self, initial_cash: float = 100000.0, base_currency: str = "USD"):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.base_currency = base_currency
        self.positions: Dict[str, float] = defaultdict(float)  # symbol -> net qty
        self.position_entry_prices: Dict[str, float] = {}
        self.realized_pnl: float = 0.0
        self.unrealized_pnl: float = 0.0
        self.trades: List[Dict] = []
        self.equity_curve: List[tuple] = [(datetime.now(), initial_cash)]
    
    def update_position(self, fill: Fill, current_price: float):
        symbol = fill.symbol
        old_qty = self.positions[symbol]
        side_mult = 1 if fill.side == OrderSide.BUY else -1
        new_qty = old_qty + side_mult * fill.quantity
        
        # Calculate realized PnL if reducing position
        if old_qty != 0 and np.sign(old_qty) != np.sign(new_qty) or abs(new_qty) < abs(old_qty):
            # Closing or reducing
            closed_qty = min(abs(old_qty), abs(fill.quantity))
            entry_price = self.position_entry_prices.get(symbol, current_price)
            pnl = (fill.price - entry_price) * closed_qty * np.sign(old_qty)
            self.realized_pnl += pnl - fill.commission
            
            self.trades.append({
                "symbol": symbol,
                "side": fill.side.value,
                "quantity": closed_qty,
                "entry_price": entry_price,
                "exit_price": fill.price,
                "pnl": pnl - fill.commission,
                "timestamp": fill.timestamp
            })
        
        # Update position
        if new_qty != 0 and (old_qty == 0 or np.sign(old_qty) == np.sign(new_qty)):
            # Opening or increasing - update avg entry price
            if old_qty == 0:
                self.position_entry_prices[symbol] = fill.price
            else:
                total_cost = old_qty * self.position_entry_prices[symbol] + fill.quantity * fill.price
                self.position_entry_prices[symbol] = total_cost / new_qty
        
        self.positions[symbol] = new_qty
        if new_qty == 0:
            self.position_entry_prices.pop(symbol, None)
        
        self.cash -= fill.commission
        if fill.side == OrderSide.BUY:
            self.cash -= fill.price * fill.quantity
        else:
            self.cash += fill.price * fill.quantity
    
    def mark_to_market(self, prices: Dict[str, float]):
        self.unrealized_pnl = 0.0
        for symbol, qty in self.positions.items():
            if qty != 0 and symbol in prices:
                entry = self.position_entry_prices.get(symbol, prices[symbol])
                self.unrealized_pnl += (prices[symbol] - entry) * qty
        
        total_equity = self.cash + self.unrealized_pnl
        self.equity_curve.append((datetime.now(), total_equity))
        return total_equity
    
    def get_margin_used(self, prices: Dict[str, float], leverage: float = 30.0) -> float:
        margin = 0.0
        for symbol, qty in self.positions.items():
            if qty != 0 and symbol in prices:
                notional = abs(qty) * prices[symbol]
                margin += notional / leverage
        return margin
    
    def get_free_margin(self, prices: Dict[str, float], leverage: float = 30.0) -> float:
        equity = self.cash + self.unrealized_pnl
        return equity - self.get_margin_used(prices, leverage)


class Strategy(ABC):
    """Base strategy class."""
    
    def __init__(self, strategy_id: str, symbols: List[str]):
        self.strategy_id = strategy_id
        self.symbols = symbols
        self.event_bus: Optional[EventBus] = None
        self.execution_engine: Optional[ExecutionEngine] = None
        self.portfolio: Optional[Portfolio] = None
    
    def set_dependencies(self, event_bus: EventBus, execution_engine: ExecutionEngine, portfolio: Portfolio):
        self.event_bus = event_bus
        self.execution_engine = execution_engine
        self.portfolio = portfolio
    
    @abstractmethod
    def on_tick(self, event: TickEvent):
        pass
    
    @abstractmethod
    def on_bar(self, event: BarEvent):
        pass
    
    @abstractmethod
    def on_fill(self, event: Event):
        pass
    
    @abstractmethod
    def on_signal(self, event: SignalEvent):
        pass
    
    def on_session_start(self, event: Event):
        pass
    
    def on_session_end(self, event: Event):
        pass
    
    def place_order(self, order: Order):
        order.strategy_id = self.strategy_id
        if self.execution_engine:
            self.execution_engine.submit_order(order)
    
    def emit_signal(self, symbol: str, signal: float, strength: float, metadata: Dict = None):
        if self.event_bus:
            sig_event = SignalEvent(
                timestamp=datetime.now(),
                symbol=symbol,
                signal=signal,
                strength=strength,
                strategy_id=self.strategy_id,
                metadata=metadata
            )
            self.event_bus.publish(sig_event)


class BacktestEngine:
    """Main backtest engine coordinating all components."""
    
    def __init__(
        self,
        initial_cash: float = 100000.0,
        slippage_model: Optional[SlippageModel] = None,
        commission_model: Optional[CommissionModel] = None,
        latency_model: Optional[LatencyModel] = None
    ):
        self.event_bus = EventBus()
        self.execution_engine = ExecutionEngine(
            slippage_model=slippage_model or FixedSlippage(),
            commission_model=commission_model or PerLotCommission(),
            latency_model=latency_model
        )
        self.portfolio = Portfolio(initial_cash=initial_cash)
        self.strategies: List[Strategy] = []
        self.data: Dict[str, pd.DataFrame] = {}
        self.current_time: datetime = datetime.now()
        self.results: Dict = {}
        
        # Wire up event handlers
        self.execution_engine.event_bus.subscribe_all(self._on_execution_event)
    
    def add_strategy(self, strategy: Strategy):
        strategy.set_dependencies(self.event_bus, self.execution_engine, self.portfolio)
        self.strategies.append(strategy)
        
        # Subscribe strategy to events
        self.event_bus.subscribe(EventType.TICK, strategy.on_tick)
        self.event_bus.subscribe(EventType.BAR, strategy.on_bar)
        self.event_bus.subscribe(EventType.FILL, strategy.on_fill)
        self.event_bus.subscribe(EventType.SIGNAL, strategy.on_signal)
        self.event_bus.subscribe(EventType.SESSION_START, strategy.on_session_start)
        self.event_bus.subscribe(EventType.SESSION_END, strategy.on_session_end)
    
    def add_data(self, symbol: str, df: pd.DataFrame, frequency: str = "bar"):
        """Add historical data for backtesting."""
        df = df.copy()
        df = df.sort_values("datetime").reset_index(drop=True)
        self.data[symbol] = {"df": df, "frequency": frequency, "idx": 0}
    
    def run(self, start_date: datetime = None, end_date: datetime = None):
        """Run the backtest."""
        print(f"Starting backtest with {len(self.strategies)} strategies...")
        
        # Determine date range
        all_dates = []
        for symbol, data in self.data.items():
            df = data["df"]
            if start_date:
                df = df[df["datetime"] >= start_date]
            if end_date:
                df = df[df["datetime"] <= end_date]
            all_dates.extend(df["datetime"].tolist())
        
        if not all_dates:
            print("No data in range!")
            return
        
        all_dates = sorted(set(all_dates))
        print(f"Processing {len(all_dates)} time steps...")
        
        # Process each timestamp
        for i, ts in enumerate(all_dates):
            self.current_time = ts
            
            # Publish events for each symbol
            for symbol, data in self.data.items():
                df = data["df"]
                row = df[df["datetime"] == ts]
                if row.empty:
                    continue
                
                r = row.iloc[0]
                
                if data["frequency"] == "tick":
                    event = TickEvent(
                        timestamp=ts,
                        symbol=symbol,
                        bid=r["bid"],
                        ask=r["ask"],
                        volume=r.get("volume", 1.0)
                    )
                else:
                    event = BarEvent(
                        timestamp=ts,
                        symbol=symbol,
                        open_=r["open"],
                        high=r["high"],
                        low=r["low"],
                        close=r["close"],
                        volume=r.get("volume", 1.0),
                        bid_open=r.get("bid_open"),
                        bid_high=r.get("bid_high"),
                        bid_low=r.get("bid_low"),
                        bid_close=r.get("bid_close"),
                        ask_open=r.get("ask_open"),
                        ask_high=r.get("ask_high"),
                        ask_low=r.get("ask_low"),
                        ask_close=r.get("ask_close")
                    )
                
                self.execution_engine.update_market(event)
                self.event_bus.publish(event)
            
            # Mark to market
            prices = {}
            for symbol, data in self.data.items():
                df = data["df"]
                row = df[df["datetime"] == ts]
                if not row.empty:
                    prices[symbol] = row.iloc[0]["close"]
            self.portfolio.mark_to_market(prices)
            
            if i % 10000 == 0 and i > 0:
                equity = self.portfolio.equity_curve[-1][1]
                print(f"  Step {i}/{len(all_dates)} - Equity: ${equity:.2f}")
        
        self._finalize()
        print("Backtest complete!")
    
    def _on_execution_event(self, event: Event):
        if event.event_type == EventType.FILL:
            fill = event.payload["fill"]
            # Update portfolio
            prices = {fill.symbol: fill.price}
            self.portfolio.update_position(fill, fill.price)
    
    def _finalize(self):
        # Calculate final metrics
        equity_curve = pd.DataFrame(self.portfolio.equity_curve, columns=["timestamp", "equity"])
        equity_curve.set_index("timestamp", inplace=True)
        
        returns = equity_curve["equity"].pct_change().dropna()
        
        self.results = {
            "initial_cash": self.portfolio.initial_cash,
            "final_equity": equity_curve["equity"].iloc[-1],
            "total_return": (equity_curve["equity"].iloc[-1] / self.portfolio.initial_cash - 1) * 100,
            "sharpe": self._calc_sharpe(returns),
            "sortino": self._calc_sortino(returns),
            "max_drawdown": self._calc_max_dd(equity_curve["equity"]),
            "total_trades": len(self.portfolio.trades),
            "win_rate": self._calc_win_rate(),
            "profit_factor": self._calc_profit_factor(),
            "equity_curve": equity_curve,
            "trades": pd.DataFrame(self.portfolio.trades) if self.portfolio.trades else pd.DataFrame(),
            "positions": dict(self.portfolio.positions)
        }
    
    def _calc_sharpe(self, returns: pd.Series, risk_free: float = 0.0) -> float:
        if len(returns) < 2 or returns.std() == 0:
            return 0.0
        excess = returns - risk_free / 252  # daily risk free
        return np.sqrt(252) * excess.mean() / returns.std()
    
    def _calc_sortino(self, returns: pd.Series, risk_free: float = 0.0) -> float:
        if len(returns) < 2:
            return 0.0
        downside = returns[returns < 0]
        if len(downside) == 0 or downside.std() == 0:
            return 0.0
        excess = returns.mean() - risk_free / 252
        return np.sqrt(252) * excess / downside.std()
    
    def _calc_max_dd(self, equity: pd.Series) -> float:
        peak = equity.expanding().max()
        dd = (equity - peak) / peak
        return dd.min() * 100
    
    def _calc_win_rate(self) -> float:
        if not self.portfolio.trades:
            return 0.0
        wins = sum(1 for t in self.portfolio.trades if t["pnl"] > 0)
        return wins / len(self.portfolio.trades) * 100
    
    def _calc_profit_factor(self) -> float:
        if not self.portfolio.trades:
            return 0.0
        gross_profit = sum(t["pnl"] for t in self.portfolio.trades if t["pnl"] > 0)
        gross_loss = abs(sum(t["pnl"] for t in self.portfolio.trades if t["pnl"] < 0))
        if gross_loss == 0:
            return float('inf')
        return gross_profit / gross_loss
    
    def get_results(self) -> Dict:
        return self.results
    
    def plot_equity(self):
        try:
            import matplotlib.pyplot as plt
            eq = self.results["equity_curve"]
            plt.figure(figsize=(12, 6))
            plt.plot(eq.index, eq["equity"])
            plt.title(f"Equity Curve - Return: {self.results['total_return']:.2f}%")
            plt.xlabel("Time")
            plt.ylabel("Equity ($)")
            plt.grid(True)
            plt.show()
        except ImportError:
            print("matplotlib not available for plotting")


# Example usage
if __name__ == "__main__":
    # Simple demo
    engine = BacktestEngine(initial_cash=100000)
    
    # Create dummy data
    dates = pd.date_range("2024-01-01", periods=1000, freq="1min")
    np.random.seed(42)
    price = 1.0800 + np.cumsum(np.random.randn(1000) * 0.0001)
    
    df = pd.DataFrame({
        "datetime": dates,
        "open": price,
        "high": price + np.abs(np.random.randn(1000) * 0.00005),
        "low": price - np.abs(np.random.randn(1000) * 0.00005),
        "close": price,
        "volume": np.random.randint(100, 1000, 1000),
        "bid": price - 0.00005,
        "ask": price + 0.00005
    })
    
    engine.add_data("EUR/USD", df)
    
    # Simple mean reversion strategy
    class MeanReversion(Strategy):
        def __init__(self):
            super().__init__("mean_rev", ["EUR/USD"])
            self.lookback = 20
            self.z_threshold = 2.0
            self.position_size = 10000
        
        def on_bar(self, event: BarEvent):
            symbol = event.payload["symbol"]
            close = event.payload["close"]
            
            # Simple z-score
            if not hasattr(self, 'prices'):
                self.prices = []
            self.prices.append(close)
            
            if len(self.prices) > self.lookback:
                self.prices.pop(0)
                mean = np.mean(self.prices)
                std = np.std(self.prices)
                z = (close - mean) / std if std > 0 else 0
                
                if z > self.z_threshold and self.portfolio.positions[symbol] <= 0:
                    # Short
                    order = Order(
                        symbol=symbol,
                        side=OrderSide.SELL,
                        order_type=OrderType.MARKET,
                        quantity=self.position_size
                    )
                    self.place_order(order)
                elif z < -self.z_threshold and self.portfolio.positions[symbol] >= 0:
                    # Long
                    order = Order(
                        symbol=symbol,
                        side=OrderSide.BUY,
                        order_type=OrderType.MARKET,
                        quantity=self.position_size
                    )
                    self.place_order(order)
        
        def on_tick(self, event: TickEvent): pass
        def on_fill(self, event: Event): pass
        def on_signal(self, event: SignalEvent): pass
    
    engine.add_strategy(MeanReversion())
    engine.run()
    
    results = engine.get_results()
    print(f"\nResults:")
    print(f"  Total Return: {results['total_return']:.2f}%")
    print(f"  Sharpe: {results['sharpe']:.2f}")
    print(f"  Max DD: {results['max_drawdown']:.2f}%")
    print(f"  Trades: {results['total_trades']}")
    print(f"  Win Rate: {results['win_rate']:.1f}%")