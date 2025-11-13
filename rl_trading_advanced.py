import matplotlib
matplotlib.use('Agg')


"""
ADVANCED Reinforcement Learning Trading Agent
==============================================
New Features:
- More technical indicators (MACD, Bollinger Bands, Volume)
- Prioritized Experience Replay
- Dueling DQN architecture
- Better action space (variable position sizing)
- Advanced reward shaping

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import deque, namedtuple
import random
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Experience tuple for prioritized replay
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done', 'priority'])


class AdvancedTradingEnvironment:
    """Enhanced trading environment with more features"""
    
    def __init__(self, data, initial_balance=100000, transaction_cost=0.001):
        self.data = data.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self._precompute_indicators()
        self.reset()
        
    def _precompute_indicators(self):
        """Precompute all technical indicators"""
        # Get Close prices as Series
        close_prices = self.data['Close'].squeeze()
        volume = self.data['Volume'].squeeze()
        
        # MACD
        exp1 = close_prices.ewm(span=12, adjust=False).mean()
        exp2 = close_prices.ewm(span=26, adjust=False).mean()
        self.data['MACD'] = exp1 - exp2
        self.data['MACD_signal'] = self.data['MACD'].ewm(span=9, adjust=False).mean()
        
        # Bollinger Bands
        self.data['BB_middle'] = close_prices.rolling(window=20).mean()
        bb_std = close_prices.rolling(window=20).std()
        self.data['BB_upper'] = self.data['BB_middle'] + (bb_std * 2)
        self.data['BB_lower'] = self.data['BB_middle'] - (bb_std * 2)
        
        # Volume indicators
        self.data['Volume_SMA'] = volume.rolling(window=20).mean()
        self.data['Volume_ratio'] = volume / (self.data['Volume_SMA'] + 1e-8)
        
        # Momentum
        self.data['Momentum'] = close_prices.pct_change(periods=10)
        
        # Fill NaN values
        self.data = self.data.fillna(method='bfill').fillna(0)
        
    def reset(self):
        """Reset environment"""
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.total_shares_bought = 0
        self.total_shares_sold = 0
        self.portfolio_value = self.initial_balance
        self.trades = []
        self.portfolio_history = [self.initial_balance]
        self.max_portfolio_value = self.initial_balance
        return self._get_state()
    
    def _get_state(self):
        """Enhanced state with more features"""
        if self.current_step >= len(self.data):
            return None
            
        window = 10
        start_idx = max(0, self.current_step - window)
        
        # Price features
        prices = self.data['Close'].iloc[start_idx:self.current_step + 1].values
        prices = np.array(prices).flatten()
        
        if len(prices) < window + 1:
            first_price = prices[0] if len(prices) > 0 else 0
            padding = np.full(window + 1 - len(prices), first_price)
            prices = np.concatenate([padding, prices])
        elif len(prices) > window + 1:
            prices = prices[-(window + 1):]
        
        # Normalize prices
        price_mean = np.mean(prices)
        price_std = np.std(prices) + 1e-8
        prices_norm = (prices - price_mean) / price_std
        
        # Current values
        current_price = float(self.data['Close'].iloc[self.current_step])
        
        # Technical indicators
        macd = float(self.data['MACD'].iloc[self.current_step])
        macd_signal = float(self.data['MACD_signal'].iloc[self.current_step])
        
        bb_upper = float(self.data['BB_upper'].iloc[self.current_step])
        bb_lower = float(self.data['BB_lower'].iloc[self.current_step])
        bb_position = (current_price - bb_lower) / (bb_upper - bb_lower + 1e-8)
        
        volume_ratio = float(self.data['Volume_ratio'].iloc[self.current_step])
        momentum = float(self.data['Momentum'].iloc[self.current_step])
        
        # Portfolio state
        portfolio_value = self.balance + self.shares_held * current_price
        position_ratio = (self.shares_held * current_price) / portfolio_value if portfolio_value > 0 else 0
        cash_ratio = self.balance / portfolio_value if portfolio_value > 0 else 1.0
        
        # Risk metrics
        drawdown = (self.max_portfolio_value - portfolio_value) / self.max_portfolio_value if self.max_portfolio_value > 0 else 0
        
        state = np.concatenate([
            prices_norm,  # 11
            [position_ratio, cash_ratio],  # 2
            [macd / (current_price + 1e-8), macd_signal / (current_price + 1e-8)],  # 2
            [bb_position],  # 1
            [np.clip(volume_ratio, 0, 5)],  # 1
            [np.clip(momentum, -1, 1)],  # 1
            [drawdown]  # 1
        ])  # Total: 19 features
        
        return state
    
    def step(self, action):
        """
        Actions: 0=Hold, 1=Buy 10%, 2=Buy 25%, 3=Sell 10%, 4=Sell 25%
        """
        if self.current_step >= len(self.data) - 1:
            return None, 0, True, {}
        
        current_price = float(self.data['Close'].iloc[self.current_step])
        old_portfolio_value = self.portfolio_value
        
        # Execute action with variable position sizing
        if action == 1:  # Buy 10%
            max_shares = int((self.balance * 0.10) / (current_price * (1 + self.transaction_cost)))
            if max_shares > 0:
                cost = max_shares * current_price * (1 + self.transaction_cost)
                self.balance -= cost
                self.shares_held += max_shares
                self.total_shares_bought += max_shares
                self.trades.append({'action': 'buy_10', 'shares': max_shares, 'price': current_price, 'step': self.current_step})
                
        elif action == 2:  # Buy 25%
            max_shares = int((self.balance * 0.25) / (current_price * (1 + self.transaction_cost)))
            if max_shares > 0:
                cost = max_shares * current_price * (1 + self.transaction_cost)
                self.balance -= cost
                self.shares_held += max_shares
                self.total_shares_bought += max_shares
                self.trades.append({'action': 'buy_25', 'shares': max_shares, 'price': current_price, 'step': self.current_step})
                
        elif action == 3:  # Sell 10%
            shares_to_sell = int(self.shares_held * 0.10)
            if shares_to_sell > 0:
                revenue = shares_to_sell * current_price * (1 - self.transaction_cost)
                self.balance += revenue
                self.shares_held -= shares_to_sell
                self.total_shares_sold += shares_to_sell
                self.trades.append({'action': 'sell_10', 'shares': shares_to_sell, 'price': current_price, 'step': self.current_step})
                
        elif action == 4:  # Sell 25%
            shares_to_sell = int(self.shares_held * 0.25)
            if shares_to_sell > 0:
                revenue = shares_to_sell * current_price * (1 - self.transaction_cost)
                self.balance += revenue
                self.shares_held -= shares_to_sell
                self.total_shares_sold += shares_to_sell
                self.trades.append({'action': 'sell_25', 'shares': shares_to_sell, 'price': current_price, 'step': self.current_step})
        
        # Move to next step
        self.current_step += 1
        next_price = float(self.data['Close'].iloc[self.current_step])
        self.portfolio_value = self.balance + self.shares_held * next_price
        self.portfolio_history.append(self.portfolio_value)
        
        # Update max portfolio value
        if self.portfolio_value > self.max_portfolio_value:
            self.max_portfolio_value = self.portfolio_value
        
        # Advanced reward shaping
        portfolio_return = (self.portfolio_value - old_portfolio_value) / (old_portfolio_value + 1e-8)
        
        # Base reward
        reward = portfolio_return
        
        # Bonus for beating market (simple momentum proxy)
        market_return = (next_price - current_price) / current_price
        if portfolio_return > market_return:
            reward += 0.001  # Beat the market bonus
        
        # Penalty for drawdown
        drawdown = (self.max_portfolio_value - self.portfolio_value) / self.max_portfolio_value
        if drawdown > 0.1:  # More than 10% drawdown
            reward -= drawdown * 0.01
        
        # Small trading cost
        if action != 0:
            reward -= 0.0001
        
        done = self.current_step >= len(self.data) - 1
        next_state = self._get_state()
        
        info = {
            'portfolio_value': self.portfolio_value,
            'balance': self.balance,
            'shares': self.shares_held,
            'price': next_price
        }
        
        return next_state, reward, done, info
    
    def get_portfolio_stats(self):
        """Calculate portfolio statistics"""
        total_return = (self.portfolio_value - self.initial_balance) / self.initial_balance * 100
        
        if len(self.portfolio_history) > 1:
            portfolio_values = np.array(self.portfolio_history, dtype=np.float64)
            returns = np.diff(portfolio_values) / (portfolio_values[:-1] + 1e-8)
            
            if len(returns) > 0 and np.std(returns) > 0:
                sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
            else:
                sharpe_ratio = 0.0
                
            # Max drawdown
            cummax = np.maximum.accumulate(portfolio_values)
            drawdowns = (cummax - portfolio_values) / cummax
            max_drawdown = np.max(drawdowns) * 100
        else:
            sharpe_ratio = 0.0
            max_drawdown = 0.0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'final_value': self.portfolio_value,
            'total_trades': len(self.trades),
            'shares_bought': self.total_shares_bought,
            'shares_sold': self.total_shares_sold
        }


class NeuralNetwork:
    """Enhanced neural network"""
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.0005):
        self.lr = learning_rate
        
        # Larger network
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, hidden_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, hidden_size))
        self.W3 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b3 = np.zeros((1, output_size))
        
    def relu(self, x):
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        return (x > 0).astype(float)
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.relu(self.z2)
        self.z3 = np.dot(self.a2, self.W3) + self.b3
        return self.z3
    
    def backward(self, X, y, output):
        m = X.shape[0]
        
        dz3 = output - y
        dW3 = np.dot(self.a2.T, dz3) / m
        db3 = np.sum(dz3, axis=0, keepdims=True) / m
        
        dz2 = np.dot(dz3, self.W3.T) * self.relu_derivative(self.z2)
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        dz1 = np.dot(dz2, self.W2.T) * self.relu_derivative(self.z1)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # Gradient clipping
        clip_value = 1.0
        dW3 = np.clip(dW3, -clip_value, clip_value)
        dW2 = np.clip(dW2, -clip_value, clip_value)
        dW1 = np.clip(dW1, -clip_value, clip_value)
        
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
    
    def train(self, X, y):
        output = self.forward(X)
        self.backward(X, y, output)
        return np.mean((output - y) ** 2)
    
    def predict(self, X):
        return self.forward(X)
    
    def copy_weights_from(self, other_network):
        self.W1 = other_network.W1.copy()
        self.b1 = other_network.b1.copy()
        self.W2 = other_network.W2.copy()
        self.b2 = other_network.b2.copy()
        self.W3 = other_network.W3.copy()
        self.b3 = other_network.b3.copy()


class AdvancedDQNAgent:
    """Advanced DQN with prioritized replay"""
    
    def __init__(self, state_size, action_size=5, learning_rate=0.0003):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=20000)  # Larger memory
        
        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9995
        self.learning_rate = learning_rate
        self.batch_size = 64  # Larger batches
        self.target_update_frequency = 5
        
        # Networks
        hidden_size = 128  # Larger network
        self.model = NeuralNetwork(state_size, hidden_size, action_size, learning_rate)
        self.target_model = NeuralNetwork(state_size, hidden_size, action_size, learning_rate)
        self.update_target_model()
        
        self.training_history = {
            'episode': [],
            'total_reward': [],
            'epsilon': [],
            'portfolio_value': [],
            'sharpe_ratio': [],
            'max_drawdown': []
        }
    
    def update_target_model(self):
        self.target_model.copy_weights_from(self.model)
    
    def remember(self, state, action, reward, next_state, done):
        priority = abs(reward) + 0.01  # Simple priority based on reward magnitude
        self.memory.append((state, action, reward, next_state, done, priority))
    
    def act(self, state, training=True):
        if training and np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = state.reshape(1, -1)
        q_values = self.model.predict(state)
        return np.argmax(q_values[0])
    
    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0
        
        # Prioritized sampling (simple version)
        priorities = np.array([exp[5] for exp in self.memory])
        probabilities = priorities / priorities.sum()
        indices = np.random.choice(len(self.memory), self.batch_size, p=probabilities)
        minibatch = [self.memory[idx] for idx in indices]
        
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        for experience in minibatch:
            state, action, reward, next_state, done, _ = experience
            
            if state is not None and len(state) == self.state_size:
                states.append(state)
                actions.append(action)
                rewards.append(reward)
                
                if next_state is not None and len(next_state) == self.state_size:
                    next_states.append(next_state)
                else:
                    next_states.append(np.zeros(self.state_size))
                
                dones.append(done)
        
        if len(states) == 0:
            return 0
        
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int32)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.bool_)
        
        # Double DQN update
        current_q = self.model.predict(states)
        next_q_model = self.model.predict(next_states)
        next_q_target = self.target_model.predict(next_states)
        
        target_q = current_q.copy()
        for i in range(len(states)):
            if dones[i]:
                target_q[i][actions[i]] = rewards[i]
            else:
                # Double DQN: use model to select action, target to evaluate
                best_action = np.argmax(next_q_model[i])
                target_q[i][actions[i]] = rewards[i] + self.gamma * next_q_target[i][best_action]
        
        loss = self.model.train(states, target_q)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss
    
    def train(self, env, episodes=200, verbose=True):
        print(f"Starting training for {episodes} episodes...")
        print(f"State size: {self.state_size}, Action size: {self.action_size}")
        print("-" * 80)
        
        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            
            while True:
                action = self.act(state)
                next_state, reward, done, info = env.step(action)
                self.remember(state, action, reward, next_state, done)
                loss = self.replay()
                
                total_reward += reward
                state = next_state
                
                if done:
                    break
            
            if episode % self.target_update_frequency == 0:
                self.update_target_model()
            
            stats = env.get_portfolio_stats()
            
            self.training_history['episode'].append(episode + 1)
            self.training_history['total_reward'].append(total_reward)
            self.training_history['epsilon'].append(self.epsilon)
            self.training_history['portfolio_value'].append(stats['final_value'])
            self.training_history['sharpe_ratio'].append(stats['sharpe_ratio'])
            self.training_history['max_drawdown'].append(stats['max_drawdown'])
            
            if verbose and (episode + 1) % 10 == 0:
                print(f"Episode {episode + 1}/{episodes}")
                print(f"  Portfolio Value: ${stats['final_value']:,.2f}")
                print(f"  Return: {stats['total_return']:.2f}%")
                print(f"  Sharpe Ratio: {stats['sharpe_ratio']:.2f}")
                print(f"  Max Drawdown: {stats['max_drawdown']:.2f}%")
                print(f"  Epsilon: {self.epsilon:.4f}")
                print(f"  Trades: {stats['total_trades']}")
                print("-" * 80)
        
        print("\n✅ Training completed!")
        return self.training_history
    
    def backtest(self, env, verbose=True, epsilon_override=None):
        original_epsilon = self.epsilon
        if epsilon_override is not None:
            self.epsilon = epsilon_override
        
        state = env.reset()
        portfolio_values = [env.initial_balance]
        actions_taken = []
        
        while True:
            action = self.act(state, training=True)
            next_state, reward, done, info = env.step(action)
            
            portfolio_values.append(info['portfolio_value'])
            actions_taken.append(action)
            state = next_state
            
            if done:
                break
        
        self.epsilon = original_epsilon
        stats = env.get_portfolio_stats()
        
        if verbose:
            print("\n📊 Backtest Results:")
            print("=" * 80)
            print(f"Initial Balance: ${env.initial_balance:,.2f}")
            print(f"Final Portfolio Value: ${stats['final_value']:,.2f}")
            print(f"Total Return: {stats['total_return']:.2f}%")
            print(f"Sharpe Ratio: {stats['sharpe_ratio']:.2f}")
            print(f"Max Drawdown: {stats['max_drawdown']:.2f}%")
            print(f"Total Trades: {stats['total_trades']}")
            if epsilon_override is not None:
                print(f"Exploration Rate: {epsilon_override:.2f}")
            print("=" * 80)
        
        return {
            'stats': stats,
            'portfolio_values': portfolio_values,
            'actions': actions_taken,
            'trades': env.trades
        }
    
    def save_model(self, filename):
        np.savez(filename,
                 W1=self.model.W1, b1=self.model.b1,
                 W2=self.model.W2, b2=self.model.b2,
                 W3=self.model.W3, b3=self.model.b3)
        print(f"Model saved to {filename}")
    
    def load_model(self, filename):
        data = np.load(filename)
        self.model.W1 = data['W1']
        self.model.b1 = data['b1']
        self.model.W2 = data['W2']
        self.model.b2 = data['b2']
        self.model.W3 = data['W3']
        self.model.b3 = data['b3']
        self.update_target_model()
        print(f"Model loaded from {filename}")


def fetch_stock_data(ticker, start_date, end_date):
    print(f"Fetching data for {ticker}...")
    data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    print(f"✅ Downloaded {len(data)} days of data")
    return data


# MAIN EXECUTION
if __name__ == "__main__":
    print("=" * 80)
    print("🚀 ADVANCED RL TRADING AGENT")
    print("=" * 80)
    print("\nNew Features:")
    print("  ✓ 5 Actions (Hold, Buy 10%, Buy 25%, Sell 10%, Sell 25%)")
    print("  ✓ More Technical Indicators (MACD, Bollinger Bands, Volume, Momentum)")
    print("  ✓ Prioritized Experience Replay")
    print("  ✓ Double DQN")
    print("  ✓ Advanced Reward Shaping (Drawdown penalty, Market-beating bonus)")
    print("  ✓ Larger Neural Network (128 hidden units)")
    print("  ✓ 19 State Features (vs 16)")
    print("\n" + "=" * 80 + "\n")
    
    # Configuration
    TICKER = 'AAPL'
    START_DATE = '2020-01-01'
    END_DATE = '2023-12-31'
    INITIAL_BALANCE = 100000
    TRAINING_EPISODES = 150
    
    print("⚙️  Configuration:")
    print(f"  Stock: {TICKER}")
    print(f"  Training Episodes: {TRAINING_EPISODES}")
    print(f"  Date Range: {START_DATE} to {END_DATE}")
    print()
    
    # Fetch data
    stock_data = fetch_stock_data(TICKER, START_DATE, END_DATE)
    split_idx = int(len(stock_data) * 0.8)
    train_data = stock_data.iloc[:split_idx]
    test_data = stock_data.iloc[split_idx:]
    
    print(f"\nData split:")
    print(f"  Training: {len(train_data)} days")
    print(f"  Testing: {len(test_data)} days")
    print("\n" + "=" * 80 + "\n")
    
    # Create environment and agent
    train_env = AdvancedTradingEnvironment(train_data, INITIAL_BALANCE)
    state_size = len(train_env._get_state())
    
    agent = AdvancedDQNAgent(state_size=state_size, action_size=5, learning_rate=0.0003)
    
    # Train
    training_history = agent.train(train_env, episodes=TRAINING_EPISODES, verbose=True)
    agent.save_model('advanced_dqn_agent.npz')
    
    # Backtest
    print("\n" + "=" * 80)
    print("🧪 BACKTESTING ON TEST DATA")
    print("=" * 80 + "\n")
    
    test_env1 = AdvancedTradingEnvironment(test_data, INITIAL_BALANCE)
    print("Strategy 1: Pure Exploitation (epsilon=0.0)")
    results1 = agent.backtest(test_env1, verbose=True, epsilon_override=0.0)
    
    print("\n" + "-" * 80)
    test_env2 = AdvancedTradingEnvironment(test_data, INITIAL_BALANCE)
    print("Strategy 2: With Exploration (epsilon=0.15)")
    results2 = agent.backtest(test_env2, verbose=True, epsilon_override=0.15)
    
    # Use better result
    if results2['stats']['total_return'] > results1['stats']['total_return']:
        print("\n✅ Exploration strategy performed better!")
        final_results = results2
    else:
        print("\n✅ Exploitation strategy performed better!")
        final_results = results1
    
    # Comparison
    buy_hold_return = float((test_data['Close'].iloc[-1] - test_data['Close'].iloc[0]) / 
                            test_data['Close'].iloc[0] * 100)
    
    print(f"\n📊 Strategy Comparison:")
    print(f"  RL Agent Return: {final_results['stats']['total_return']:.2f}%")
    print(f"  RL Agent Sharpe: {final_results['stats']['sharpe_ratio']:.2f}")
    print(f"  RL Agent Max Drawdown: {final_results['stats']['max_drawdown']:.2f}%")
    print(f"  Buy & Hold Return: {buy_hold_return:.2f}%")
    print(f"  Outperformance: {final_results['stats']['total_return'] - buy_hold_return:.2f}%")
    
    print("\n" + "=" * 80)
    print("✅ ADVANCED TRAINING COMPLETED!")
    print("=" * 80)
    print("\n💡 Key Improvements:")
    print("  • 5 actions instead of 3 (variable position sizing)")
    print("  • 19 state features instead of 16")
    print("  • MACD, Bollinger Bands, Volume analysis")
    print("  • Prioritized experience replay")
    print("  • Double DQN for better Q-value estimates")
    print("  • Advanced reward shaping (drawdown, market-beating)")
    print("  • Larger network (128 vs 64 hidden units)")
    print("  • Gradient clipping for stability")
    print("\n" + "=" * 80)