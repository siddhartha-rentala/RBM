import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

class KondratyevDataProcessor:
    def __init__(self, n_bits=16, window_size=63, sigma_clip=5.0):
        self.n_bits = n_bits
        self.window_size = window_size
        self.sigma_clip = sigma_clip # number of std devs for clipping
        self.max_val = (2 ** n_bits) - 1 # max integer representable with n_bits
        self.scaler = StandardScaler()
        self.feature_names = [] # Stores original return column names
        
    def prepare_data(self, df):
        """
        Corrected Pipeline:
        1. Calculate Vol Regimes (Keep as 0/1).
        2. Z-Score & Clip Returns (Only Returns).
        3. Convert Returns to 16-bit Binary.
        4. Concatenate [16-bit Returns] + [1-bit Vol Flags].
        """
        data = df.copy()
        if 'Dates' in data.columns:
            data = data.drop(columns=['Dates']) # drops 'Dates'
            
        self.feature_names = list(data.columns)
        n_features = len(self.feature_names)
        
        # implement volatility regime calculation as defined in section 4.3 of Kondratyev et al. (2020)
        vol_flags = pd.DataFrame(index=data.index)
        for col in self.feature_names:
            rolling_vol = data[col].rolling(window=self.window_size).std()
            median_vol = rolling_vol.median() # Global median (Kondratyev approach)
            # 0/1 flag -> low/high volatility
            vol_flags[f"{col}_vol"] = (rolling_vol > median_vol).astype(int)
            
        # Drop NaN caused by rolling window from BOTH datasets to keep alignment
        valid_indices = vol_flags.dropna().index
        data = data.loc[valid_indices]
        vol_flags = vol_flags.loc[valid_indices]
        
        # process returns only - we don't need to clip/scale binary flags
        # scaler ONLY on returns, not on binary flags
        z_scored = self.scaler.fit_transform(data)
        
        # Clip to Fixed Bounds (Stationarity enforcement)
        clipped = np.clip(z_scored, -self.sigma_clip, self.sigma_clip)
        
        # Map [-5, +5] -> [0, 1] so that we can convert to Int without breaking the RBM 
        normalized = (clipped - (-self.sigma_clip)) / (2 * self.sigma_clip) # the math is: (x + 5) / 10 for sigma_clip=5

        # Convert to Int -> Binary Matrix
        # Safety clip to ensure we don't exceed max_val due to float precision 
        integers = np.clip(np.floor(normalized * self.max_val), 0, self.max_val).astype(int)
        binary_returns = self._int_to_binary_matrix(integers)
        
        # results shape: [Rows, (N_features * 16) + N_features]
        # returns is the first (N_features * 16) columns
        # volatility flags are the last N_features columns - these are the tail dependence we see in sec 4.3 
        final_matrix = np.hstack([binary_returns, vol_flags.values])
        
        return final_matrix

    def _int_to_binary_matrix(self, int_array):
        rows, cols = int_array.shape
        bit_matrix = np.zeros((rows, cols * self.n_bits), dtype=np.float32)
        for i in range(self.n_bits):
            # Extract bit i (big-endian order - most significant bit first)
            bit_val = (int_array >> (self.n_bits - 1 - i)) & 1
            bit_matrix[:, i::self.n_bits] = bit_val
        return bit_matrix

    def inverse_transform(self, binary_matrix):
        """
        Reverses the transform. 
        ignores the Volatility Indicators at the end of the matrix
        and only reconstruct the returns.
        """
        rows = binary_matrix.shape[0]
        n_features = len(self.feature_names)
        
        # only consider return bits
        # The returns occupy the first (n_features * 16) columns
        returns_width = n_features * self.n_bits
        binary_returns = binary_matrix[:, :returns_width]
        
        # reconstruct integers from binary  
        reconstructed_ints = np.zeros((rows, n_features), dtype=int)
        for i in range(self.n_bits):
            bit_vals = binary_returns[:, i::self.n_bits]
            reconstructed_ints += bit_vals.astype(int) * (2 ** (self.n_bits - 1 - i))
            
        # map integer [0,1] back to z-scores
        normalized = reconstructed_ints / self.max_val
        z_scores = normalized * (2 * self.sigma_clip) - self.sigma_clip
        
        # go from z scores to real values
        real_values = self.scaler.inverse_transform(z_scores)
        
        return pd.DataFrame(real_values, columns=self.feature_names)
    

import torch
import torch.nn as nn
import torch.nn.functional as F

class BernoulliRBM(nn.Module):
    def __init__(self, n_visible, n_hidden, learning_rate=0.01, momentum=0.5, weight_decay=0.0002):
        """
        Architecture defined in Kondratyev Sec 2 & Hinton Sec 2 

        Momentum is used to speed up training and stabilize updates and initialized at 0.5 as per Hinton Sec 9.

        """
        super().__init__()
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.lr = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        
        # Weights & Biases Initialization (Hinton Sec 8)
        # Weights: Small random values (Gaussian 0.01) [cite: 881]
        self.weights = nn.Parameter(torch.randn(n_visible, n_hidden) * 0.01)
        
        # biases Initialize to 0 according to Hinton
        # We will update v_bias specifically using the data later with the log(p_i / (1-p_i)) trick 
        self.v_bias = nn.Parameter(torch.zeros(n_visible))
        self.h_bias = nn.Parameter(torch.zeros(n_hidden)) # [cite: 891]
        
        # Momentum Velocity Buffers (Hinton Eq 12) - the idea is to incfrease the speed of descent for consistent gradients so we can use higher learning rates
        # AND dampens oscillations (noise), allowing for stable training at higher learning rates.
        self.register_buffer('w_velocity', torch.zeros(n_visible, n_hidden))
        self.register_buffer('vb_velocity', torch.zeros(n_visible))
        self.register_buffer('hb_velocity', torch.zeros(n_hidden))

    def initialize_visible_biases(self, data):
        """
        Implements Hinton's Section 8.1 Recipe
        Sets visible biases to log(p_i / (1 - p_i)) where p_i is the proportion 
        of training vectors where unit i is on.
        """
        # calculate p_i (empirical mean of each feature)
        # Ensure data is floating point for mean calculation
        p = torch.mean(data.float(), dim=0)
        
        # If p=0 or p=1, log-odds will be infinite. Clamp to stable range.
        p = torch.clamp(p, 0.0001, 0.9999)
        
        # Calculate log-odds (inverse sigmoid) 
        # bias = ln(p) - ln(1 - p) = ln (p / (1 - p))
        initial_biases = torch.log(p) - torch.log(1 - p)
        
        # updates visible biases
        with torch.no_grad():
            self.v_bias.data = initial_biases

    def sample_hidden(self, v_probs):
        """
        Forward Pass: Visible -> Hidden
        Equation: P(h=1|v) = sigmoid(b + W'v) (Hinton Eq 7) 
        Because the graph is bipartite there are no intra-layer connections among the hidden units or the visible units.
        the hidden neurons are sampled from the visible layer and thhe associated weights

        P(h = 1|v) = sigmoid(b + W'v) = sigmoid (b_j + sum_i W_ij * v_i)
        """
        # Linear activation
        activation = F.linear(v_probs, self.weights.t(), self.h_bias)
        
        # Probability (Sigmoid)
        probs = torch.sigmoid(activation)
        
        # Sampling (Bernoulli) - Used for training "Positive Phase"
        samples = torch.bernoulli(probs) 
        
        return probs, samples

    def sample_visible(self, h_probs):
        """
        Backward Pass: Hidden -> Visible
        Equation: P(v=1|h) = sigmoid(a + Wh) (Hinton Eq 8) 
        Here we reconstruct the visible layer from the hidden representation. This is our <vh>_model

        the visible neurons are sampled from the hidden layer and the associated weights

        P(v = 1|h) = sigmoid(a + Wh) = sigmoid (a_i + sum_j W_ij * h_j)
        """
        # Linear activation
        activation = F.linear(h_probs, self.weights, self.v_bias)
        
        # Probability (Sigmoid)
        probs = torch.sigmoid(activation)
        
        # Sampling - Used for reconstruction? 
        # Hinton Tip: Use PROBABILITIES for the negative phase update to reduce noise - p_j instead of h_j samples
        samples = torch.bernoulli(probs)
        
        return probs, samples

    def contrastive_divergence_step(self, v_data):
        """
        The Training Loop (CD-1)
        Implements Hinton Eq & Project Task B - same algo
        1. Positive Phase: Compute hidden probabilities and samples from data.
        2. Negative Phase: Reconstruct visible layer and compute hidden probabilities from reconstruction.
        3. Compute gradients based on positive and negative associations.
        4. Update weights and biases using momentum and weight decay.
        Returns the reconstruction error for monitoring.

        Note that we use CD-1 (one Gibbs step) for efficiency as per Hinton Sec 10.
        """
        
        # Positive Phase - this is the v_ih_i from the data
        # v_data = binary input matrix - cheks done in code
        pos_h_prob, pos_h_sample = self.sample_hidden(v_data)
        
        # Positive Association: <v_i h_j>_data
        # We use the probabilities for stability (Hinton Sec 3.3) - reduces noise by using p_j (where p(h_j=1|v) = p_j)
        positive_grad = torch.matmul(v_data.t(), pos_h_prob)

        # Negative Phase model
        # Gibbs Step 1: h -> v (Reconstruction)
        # Use SAMPLE of hidden to drive reconstruction (Hinton Sec 3.1) 
        neg_v_prob, neg_v_sample = self.sample_visible(pos_h_sample)
        
        # Gibbs Step 2: v -> h (Hidden state of the reconstruction) 
        neg_h_prob, _ = self.sample_hidden(neg_v_prob) # Use Prob here 
        
        # Negative Association: <v_i h_j>_recon 
        # this is the v_ih_i from the model -> here we are decreasing weights that the model incorrectly estimates
        negative_grad = torch.matmul(neg_v_prob.t(), neg_h_prob)
        
        # Compute Gradients (CD-1) 
        batch_size = v_data.size(0)
        w_grad = (positive_grad - negative_grad) / batch_size
        vb_grad = torch.sum(v_data - neg_v_prob, dim=0) / batch_size # visible bias gradient
        hb_grad = torch.sum(pos_h_prob - neg_h_prob, dim=0) / batch_size # hidden bias gradient
        
        # Apply Updates with Momentum & Weight Decay (Hinton Sec 9, 10) 
        # w_new = momentum * w_old + lr * (grad - decay * weights)
        
        # Update Velocity
        self.w_velocity = self.momentum * self.w_velocity + self.lr * (w_grad - self.weight_decay * self.weights)
        self.vb_velocity = self.momentum * self.vb_velocity + self.lr * vb_grad
        self.hb_velocity = self.momentum * self.hb_velocity + self.lr * hb_grad
        
        # Apply Velocity to Parameters
        with torch.no_grad():
            self.weights += self.w_velocity
            self.v_bias += self.vb_velocity
            self.h_bias += self.hb_velocity
            
        # Return reconstruction error (proxy for progress)
        error = torch.mean((v_data - neg_v_prob)**2)
        return error # this is the mean squared error 
    
    def generate(self, initial_data, n_samples, k_thermalization=1000):
        """
        Generation (Kondratyev Algo 4).
        Runs Gibbs sampling for K steps to thermalize.
        
        This implements the "Memory" mechanism: by initializing the chain 
        with the previous sample and running limited K steps (instead of infinite),
        we preserve the autocorrelation (volatility clustering) of the market.
        
        Args:
            initial_data: Tensor (1, n_visible) - The seed day (usually real data)
            n_samples: Int - Number of days to simulate
            k_thermalization: Int - Steps to run Gibbs sampler (K)
        """
        synthetic_data = []
        
        # Start with a real market state (seed) to seed the chain
        # Clone to avoid modifying original data
        current_v = initial_data[0:1].clone()
        
        print(f"Generating {n_samples} samples (K={k_thermalization})...")
        
        with torch.no_grad():
            for _ in range(n_samples):
                v = current_v
                
                # Thermalization Loop (The "Burn-in")  as defined in Kondratyev Algo 4
                for step in range(k_thermalization):
                    # v -> h (Sample)
                    # We use binary samples (not probs) to ensure we traverse the discrete state space defined by the bottleneck
                    _, h_sample = self.sample_hidden(v)
                    
                    # h -> v (Sample)
                    # We sample visible units to get valid 0/1 bits for the next step
                    _, v_sample = self.sample_visible(h_sample)
                    
                    v = v_sample
                
                # Update state: The next day starts where this day ended
                # This carries the "market memory" forward
                current_v = v
                
                # Store result (convert to numpy for the DataProcessor)
                synthetic_data.append(current_v.cpu().numpy())
                
        return np.vstack(synthetic_data)
    

    