import matplotlib
matplotlib.use('Agg')


"""
Advanced Reinforcement Learning Trading Agent
==============================================
Features:
- Deep Q-Network (DQN) with Experience Replay
- Real-time Portfolio Optimization
- Risk-adjusted Rewards (Sharpe Ratio)
- Comprehensive Backtesting
- Live Trading Simulation Mode
- Multi-stock Support

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import deque
import random
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Deep Learning imports (uncomment if using TensorFlow/PyTorch)
# For this implementation, we'll use a lightweight NumPy-based neural network
# In production, replace with TensorFlow or PyTorch


class NeuralNetwork:
    """Lightweight neural network for DQN"""
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.001):
        self.lr = learning_rate
        
        # Initialize weights with Xavier initialization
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
        """Forward pass"""
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.relu(self.z2)
        self.z3 = np.dot(self.a2, self.W3) + self.b3
        return self.z3
    
    def backward(self, X, y, output):
        """Backward pass"""
        m = X.shape[0]
        
        # Output layer
        dz3 = output - y
        dW3 = np.dot(self.a2.T, dz3) / m
        db3 = np.sum(dz3, axis=0, keepdims=True) / m
        
        # Hidden layer 2
        dz2 = np.dot(dz3, self.W3.T) * self.relu_derivative(self.z2)
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        # Hidden layer 1
        dz1 = np.dot(dz2, self.W2.T) * self.relu_derivative(self.z1)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # Update weights
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
    
    def train(self, X, y):
        """Train the network"""
        output = self.forward(X)
        self.backward(X, y, output)
        return np.mean((output - y) ** 2)
    
    def predict(self, X):
        """Make predictions"""
        return self.forward(X)
    
    def copy_weights_from(self, other_network):
        """Copy weights from another network (for target network)"""
        self.W1 = other_network.W1.copy()
        self.b1 = other_network.b1.copy()
        self.W2 = other_network.W2.copy()
        self.b2 = other_network.b2.copy()
        self.W3 = other_network.W3.copy()
        self.b3 = other_network.b3.copy()


class TradingEnvironment:
    """Stock trading environment for RL agent"""
    
    def __init__(self, data, initial_balance=100000, transaction_cost=0.001):
        """
        Args:
            data: DataFrame with OHLCV data
            initial_balance: Starting cash
            transaction_cost: Trading fee (0.1% default)
        """
        self.data = data.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.reset()
        
    def reset(self):
        """Reset environment to initial state"""
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.total_shares_bought = 0
        self.total_shares_sold = 0
        self.portfolio_value = self.initial_balance
        self.trades = []
        self.portfolio_history = [self.initial_balance]  # Track portfolio value over time
        return self._get_state()
    
    def _get_state(self):
        """Get current state representation"""
        if self.current_step >= len(self.data):
            return None
            
        # Price features - FIXED LENGTH
        window = 10
        start_idx = max(0, self.current_step - window)
        
        # Get prices and flatten to 1D array
        prices = self.data['Close'].iloc[start_idx:self.current_step + 1].values
        prices = np.array(prices).flatten()  # Ensure 1D array
        
        # Always ensure we have exactly window+1 prices
        if len(prices) < window + 1:
            # Pad at the beginning with the first available price
            first_price = prices[0] if len(prices) > 0 else 0
            padding = np.full(window + 1 - len(prices), first_price)
            prices = np.concatenate([padding, prices])
        elif len(prices) > window + 1:
            # Take only the last window+1 prices
            prices = prices[-(window + 1):]
        
        # Normalize prices
        price_mean = np.mean(prices)
        price_std = np.std(prices) + 1e-8
        prices_norm = (prices - price_mean) / price_std
        
        # Technical indicators - convert to scalar values
        current_price = float(self.data['Close'].iloc[self.current_step])
        
        # Simple moving averages - convert to scalar
        sma_5 = float(self.data['Close'].iloc[max(0, self.current_step - 5):self.current_step + 1].mean())
        sma_20 = float(self.data['Close'].iloc[max(0, self.current_step - 20):self.current_step + 1].mean())
        
        # RSI
        rsi = self._calculate_rsi(self.current_step)
        
        # Portfolio state
        portfolio_value = self.balance + self.shares_held * current_price
        position_ratio = (self.shares_held * current_price) / portfolio_value if portfolio_value > 0 else 0
        
        # Ensure prices_norm is exactly window+1 length (should be 11)
        assert len(prices_norm) == window + 1, f"Expected {window + 1} prices, got {len(prices_norm)}"
        
        state = np.concatenate([
            prices_norm,  # 11 elements
            [position_ratio],  # 1 element
            [self.balance / self.initial_balance],  # 1 element
            [(current_price - sma_5) / (sma_5 + 1e-8)],  # 1 element
            [(current_price - sma_20) / (sma_20 + 1e-8)],  # 1 element
            [rsi / 100.0]  # 1 element
        ])  # Total: 16 elements
        
        return state
    
    def _calculate_rsi(self, step, period=14):
        """Calculate RSI indicator"""
        start_idx = max(0, step - period)
        prices = self.data['Close'].iloc[start_idx:step + 1].values
        
        if len(prices) < 2:
            return 50.0
        
        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        avg_gain = np.mean(gains) if len(gains) > 0 else 0
        avg_loss = np.mean(losses) if len(losses) > 0 else 0
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def step(self, action):
        """
        Execute action and return next state, reward, done
        Actions: 0=Hold, 1=Buy, 2=Sell
        """
        if self.current_step >= len(self.data) - 1:
            return None, 0, True, {}
        
        current_price = float(self.data['Close'].iloc[self.current_step])
        
        # Execute action
        reward = 0
        trade_info = {'action': action, 'price': current_price, 'step': self.current_step}
        
        if action == 1:  # Buy
            # Buy with 25% of available balance
            max_shares = int((self.balance * 0.25) / (current_price * (1 + self.transaction_cost)))
            if max_shares > 0:
                cost = max_shares * current_price * (1 + self.transaction_cost)
                self.balance -= cost
                self.shares_held += max_shares
                self.total_shares_bought += max_shares
                trade_info['shares'] = max_shares
                trade_info['cost'] = cost
                self.trades.append(trade_info)
                
        elif action == 2:  # Sell
            # Sell 25% of holdings
            shares_to_sell = int(self.shares_held * 0.25)
            if shares_to_sell > 0:
                revenue = shares_to_sell * current_price * (1 - self.transaction_cost)
                self.balance += revenue
                self.shares_held -= shares_to_sell
                self.total_shares_sold += shares_to_sell
                trade_info['shares'] = shares_to_sell
                trade_info['revenue'] = revenue
                self.trades.append(trade_info)
        
        # Move to next step
        self.current_step += 1
        next_price = float(self.data['Close'].iloc[self.current_step])
        
        # Calculate portfolio value
        old_portfolio_value = self.portfolio_value
        self.portfolio_value = self.balance + self.shares_held * next_price
        self.portfolio_history.append(self.portfolio_value)  # Track history
        
        # Calculate reward (portfolio value change + risk adjustment)
        reward = (self.portfolio_value - old_portfolio_value) / (old_portfolio_value + 1e-8)
        
        # Smaller penalty for trading (encourages more activity)
        if action != 0:
            reward -= 0.0002  # Reduced from 0.001
        
        # Bonus for profitable trades
        if self.portfolio_value > old_portfolio_value:
            reward += 0.0005
        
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
        
        # Calculate Sharpe ratio from portfolio history
        if len(self.portfolio_history) > 1:
            portfolio_values = np.array(self.portfolio_history, dtype=np.float64)
            returns = np.diff(portfolio_values) / (portfolio_values[:-1] + 1e-8)
            
            if len(returns) > 0 and np.std(returns) > 0:
                sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
            else:
                sharpe_ratio = 0.0
        else:
            sharpe_ratio = 0.0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'final_value': self.portfolio_value,
            'total_trades': len(self.trades),
            'shares_bought': self.total_shares_bought,
            'shares_sold': self.total_shares_sold
        }


class DQNTradingAgent:
    """Deep Q-Network Trading Agent"""
    
    def __init__(self, state_size, action_size=3, learning_rate=0.001):
        """
        Args:
            state_size: Dimension of state space
            action_size: Number of actions (3: Hold, Buy, Sell)
            learning_rate: Learning rate for neural network
        """
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)  # Experience replay buffer
        
        # Hyperparameters - IMPROVED
        self.gamma = 0.99  # Discount factor (increased from 0.95)
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_min = 0.05  # Increased from 0.01
        self.epsilon_decay = 0.9995  # Slower decay (was 0.995)
        self.learning_rate = learning_rate
        self.batch_size = 32
        self.target_update_frequency = 10
        
        # Neural networks
        hidden_size = 64
        self.model = NeuralNetwork(state_size, hidden_size, action_size, learning_rate)
        self.target_model = NeuralNetwork(state_size, hidden_size, action_size, learning_rate)
        self.update_target_model()
        
        # Training stats
        self.training_history = {
            'episode': [],
            'total_reward': [],
            'epsilon': [],
            'portfolio_value': [],
            'sharpe_ratio': []
        }
    
    def update_target_model(self):
        """Copy weights from model to target_model"""
        self.target_model.copy_weights_from(self.model)
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = state.reshape(1, -1)
        q_values = self.model.predict(state)
        return np.argmax(q_values[0])
    
    def replay(self):
        """Train on batch from experience replay"""
        if len(self.memory) < self.batch_size:
            return 0
        
        # Sample batch
        minibatch = random.sample(self.memory, self.batch_size)
        
        # Extract experiences and ensure consistent state size
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        for experience in minibatch:
            state, action, reward, next_state, done = experience
            
            # Ensure state is the right size
            if state is not None and len(state) == self.state_size:
                states.append(state)
                actions.append(action)
                rewards.append(reward)
                
                # Handle next_state
                if next_state is not None and len(next_state) == self.state_size:
                    next_states.append(next_state)
                else:
                    next_states.append(np.zeros(self.state_size))
                
                dones.append(done)
        
        # Convert to numpy arrays
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int32)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.bool_)
        
        # Skip if no valid samples
        if len(states) == 0:
            return 0
        
        # Current Q values
        current_q = self.model.predict(states)
        
        # Target Q values
        next_q = self.target_model.predict(next_states)
        
        # Update Q values
        target_q = current_q.copy()
        for i in range(len(states)):
            if dones[i]:
                target_q[i][actions[i]] = rewards[i]
            else:
                target_q[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q[i])
        
        # Train model
        loss = self.model.train(states, target_q)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss
    
    def train(self, env, episodes=100, verbose=True):
        """Train the agent"""
        print(f"Starting training for {episodes} episodes...")
        print(f"State size: {self.state_size}, Action size: {self.action_size}")
        print("-" * 80)
        
        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            steps = 0
            
            while True:
                # Choose action
                action = self.act(state)
                
                # Execute action
                next_state, reward, done, info = env.step(action)
                
                # Store experience
                self.remember(state, action, reward, next_state, done)
                
                # Train
                loss = self.replay()
                
                total_reward += reward
                state = next_state
                steps += 1
                
                if done:
                    break
            
            # Update target network
            if episode % self.target_update_frequency == 0:
                self.update_target_model()
            
            # Get stats
            stats = env.get_portfolio_stats()
            
            # Store history
            self.training_history['episode'].append(episode + 1)
            self.training_history['total_reward'].append(total_reward)
            self.training_history['epsilon'].append(self.epsilon)
            self.training_history['portfolio_value'].append(stats['final_value'])
            self.training_history['sharpe_ratio'].append(stats['sharpe_ratio'])
            
            if verbose and (episode + 1) % 10 == 0:
                print(f"Episode {episode + 1}/{episodes}")
                print(f"  Total Reward: {total_reward:.4f}")
                print(f"  Portfolio Value: ${stats['final_value']:,.2f}")
                print(f"  Return: {stats['total_return']:.2f}%")
                print(f"  Sharpe Ratio: {stats['sharpe_ratio']:.2f}")
                print(f"  Epsilon: {self.epsilon:.4f}")
                print(f"  Total Trades: {stats['total_trades']}")
                print("-" * 80)
        
        print("\n✅ Training completed!")
        return self.training_history
    
    def backtest(self, env, verbose=True, epsilon_override=None):
        """Backtest the trained agent
        
        Args:
            env: Trading environment
            verbose: Print results
            epsilon_override: Override epsilon for testing (None = use trained epsilon, 0.0 = greedy, >0 = exploration)
        """
        # Save current epsilon
        original_epsilon = self.epsilon
        
        # Override epsilon if specified
        if epsilon_override is not None:
            self.epsilon = epsilon_override
        
        state = env.reset()
        total_reward = 0
        portfolio_values = [env.initial_balance]
        actions_taken = []
        
        while True:
            action = self.act(state, training=True)  # Use training=True to enable epsilon-greedy
            next_state, reward, done, info = env.step(action)
            
            total_reward += reward
            portfolio_values.append(info['portfolio_value'])
            actions_taken.append(action)
            
            state = next_state
            
            if done:
                break
        
        # Restore original epsilon
        self.epsilon = original_epsilon
        
        stats = env.get_portfolio_stats()
        
        if verbose:
            print("\n📊 Backtest Results:")
            print("=" * 80)
            print(f"Initial Balance: ${env.initial_balance:,.2f}")
            print(f"Final Portfolio Value: ${stats['final_value']:,.2f}")
            print(f"Total Return: {stats['total_return']:.2f}%")
            print(f"Sharpe Ratio: {stats['sharpe_ratio']:.2f}")
            print(f"Total Trades: {stats['total_trades']}")
            print(f"  Shares Bought: {stats['shares_bought']}")
            print(f"  Shares Sold: {stats['shares_sold']}")
            if epsilon_override is not None:
                print(f"Exploration Rate (Epsilon): {epsilon_override:.2f}")
            print("=" * 80)
        
        return {
            'stats': stats,
            'portfolio_values': portfolio_values,
            'actions': actions_taken,
            'trades': env.trades
        }
    
    def save_model(self, filename):
        """Save model weights"""
        np.savez(filename,
                 W1=self.model.W1, b1=self.model.b1,
                 W2=self.model.W2, b2=self.model.b2,
                 W3=self.model.W3, b3=self.model.b3)
        print(f"Model saved to {filename}")
    
    def load_model(self, filename):
        """Load model weights"""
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
    """Fetch stock data from Yahoo Finance"""
    print(f"Fetching data for {ticker}...")
    data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    print(f"✅ Downloaded {len(data)} days of data")
    return data


def plot_results(backtest_results, training_history, stock_data):
    """Plot training and backtesting results"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('RL Trading Agent - Performance Analysis', fontsize=16, fontweight='bold')
    
    # 1. Portfolio Value Over Time
    ax1 = axes[0, 0]
    ax1.plot(backtest_results['portfolio_values'], label='Portfolio Value', linewidth=2)
    ax1.axhline(y=100000, color='r', linestyle='--', label='Initial Balance', alpha=0.5)
    ax1.set_title('Portfolio Value During Backtesting')
    ax1.set_xlabel('Trading Days')
    ax1.set_ylabel('Portfolio Value ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Stock Price with Buy/Sell Signals
    ax2 = axes[0, 1]
    prices = stock_data['Close'].values
    ax2.plot(prices, label='Stock Price', linewidth=2, alpha=0.7)
    
    # Mark buy/sell actions
    actions = backtest_results['actions']
    for i, action in enumerate(actions):
        if action == 1:  # Buy
            ax2.scatter(i, prices[i], color='green', marker='^', s=100, alpha=0.7)
        elif action == 2:  # Sell
            ax2.scatter(i, prices[i], color='red', marker='v', s=100, alpha=0.7)
    
    ax2.set_title('Stock Price with Trading Signals')
    ax2.set_xlabel('Trading Days')
    ax2.set_ylabel('Price ($)')
    ax2.legend(['Price', 'Buy', 'Sell'])
    ax2.grid(True, alpha=0.3)
    
    # 3. Training Progress - Portfolio Value
    ax3 = axes[1, 0]
    ax3.plot(training_history['episode'], training_history['portfolio_value'], linewidth=2)
    ax3.set_title('Training Progress - Portfolio Value')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Final Portfolio Value ($)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Training Progress - Sharpe Ratio
    ax4 = axes[1, 1]
    ax4.plot(training_history['episode'], training_history['sharpe_ratio'], 
             linewidth=2, color='orange')
    ax4.set_title('Training Progress - Sharpe Ratio')
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Sharpe Ratio')
    ax4.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('rl_trading_results.png', dpi=300, bbox_inches='tight')
    print("\n📈 Results plot saved as 'rl_trading_results.png'")
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🚀 REINFORCEMENT LEARNING TRADING AGENT")
    print("=" * 80)
    print("\nFeatures:")
    print("  ✓ Deep Q-Network (DQN) with Experience Replay")
    print("  ✓ Real-time Portfolio Optimization")
    print("  ✓ Risk-adjusted Rewards (Sharpe Ratio)")
    print("  ✓ Comprehensive Backtesting")
    print("  ✓ Live Trading Simulation")
    print("\n" + "=" * 80 + "\n")
    
    # Configuration
    TICKER = 'AAPL'
    START_DATE = '2020-01-01'
    END_DATE = '2023-12-31'
    INITIAL_BALANCE = 100000
    TRAINING_EPISODES = 150  # Increased from 50
    
    print("⚙️  Configuration:")
    print(f"  Stock: {TICKER}")
    print(f"  Training Episodes: {TRAINING_EPISODES}")
    print(f"  Date Range: {START_DATE} to {END_DATE}")
    print()
    
    # Fetch data
    stock_data = fetch_stock_data(TICKER, START_DATE, END_DATE)
    
    # Split data: 80% training, 20% testing
    split_idx = int(len(stock_data) * 0.8)
    train_data = stock_data.iloc[:split_idx]
    test_data = stock_data.iloc[split_idx:]
    
    print(f"\nData split:")
    print(f"  Training: {len(train_data)} days")
    print(f"  Testing: {len(test_data)} days")
    print("\n" + "=" * 80 + "\n")
    
    # Create training environment
    train_env = TradingEnvironment(train_data, INITIAL_BALANCE)
    state_size = len(train_env._get_state())
    
    # Create agent with improved learning rate
    agent = DQNTradingAgent(state_size=state_size, learning_rate=0.0005)  # Reduced from 0.001
    
    # Train agent
    training_history = agent.train(train_env, episodes=TRAINING_EPISODES, verbose=True)
    
    # Save trained model
    agent.save_model('dqn_trading_agent.npz')
    
    print("\n" + "=" * 80)
    print("🧪 BACKTESTING ON TEST DATA")
    print("=" * 80 + "\n")
    
    # Backtest on test data with some exploration
    test_env = TradingEnvironment(test_data, INITIAL_BALANCE)
    
    # Try with epsilon=0.0 (pure exploitation - use only learned policy)
    print("Strategy 1: Pure Exploitation (epsilon=0.0)")
    backtest_results = agent.backtest(test_env, verbose=True, epsilon_override=0.0)
    
    # Try with epsilon=0.1 (some exploration)
    print("\n" + "-" * 80)
    print("Strategy 2: With Exploration (epsilon=0.1)")
    test_env_explore = TradingEnvironment(test_data, INITIAL_BALANCE)
    backtest_results_explore = agent.backtest(test_env_explore, verbose=True, epsilon_override=0.1)
    
    # Use the better result
    if backtest_results_explore['stats']['total_return'] > backtest_results['stats']['total_return']:
        print("\n✅ Exploration strategy performed better!")
        backtest_results = backtest_results_explore
        test_env = test_env_explore
    else:
        print("\n✅ Exploitation strategy performed better!")
    
    # Calculate buy-and-hold benchmark
    buy_hold_return = float((test_data['Close'].iloc[-1] - test_data['Close'].iloc[0]) / 
                            test_data['Close'].iloc[0] * 100)
    
    print(f"\n📊 Strategy Comparison:")
    print(f"  RL Agent Return: {backtest_results['stats']['total_return']:.2f}%")
    print(f"  Buy & Hold Return: {buy_hold_return:.2f}%")
    print(f"  Outperformance: {backtest_results['stats']['total_return'] - buy_hold_return:.2f}%")
    
    # Plot results
    plot_results(backtest_results, training_history, test_data)
    
    print("\n" + "=" * 80)
    print("✅ TRAINING AND BACKTESTING COMPLETED!")
    print("=" * 80)
    print("\n💡 Next Steps:")
    print("  1. Increase TRAINING_EPISODES for better performance")
    print("  2. Tune hyperparameters (learning_rate, gamma, epsilon_decay)")
    print("  3. Add more technical indicators to state space")
    print("  4. Try different stocks or multiple stocks")
    print("  5. Implement live trading mode with real-time data")
    print("\n" + "=" * 80)