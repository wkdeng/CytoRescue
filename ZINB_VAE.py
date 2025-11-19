import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal, kl_divergence

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

import os
import tensorboard
import yaml
import datetime
import sys

class GuidedZINBVAE(nn.Module):
    def __init__(self, input_dim, target_dim, hidden_dims=[1024, 512, 256], latent_dim=50, dropout_rate=0.1):
        super(GuidedZINBVAE, self).__init__()
        
        self.input_dim = input_dim
        self.target_dim = target_dim  # Dimension of the target/label
        
        # Encoder layers - takes both input and target
        encoder_layers = []
        prev_dim = input_dim #+ target_dim  # Concatenate input with target
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout_rate))
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space
        self.mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder layers - takes both latent and target
        decoder_layers = []
        prev_dim = latent_dim #+ target_dim  # Concatenate latent with target
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            decoder_layers.append(nn.BatchNorm1d(h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            prev_dim = h_dim
        
        self.decoder = nn.Sequential(*decoder_layers)
        
        # ZINB distribution parameters
        self.mean_layer = nn.Linear(hidden_dims[0], input_dim)  # μ parameter
        self.disp_layer = nn.Linear(hidden_dims[0], input_dim)  # α parameter (dispersion)
        self.pi_layer = nn.Linear(hidden_dims[0], input_dim)    # π parameter (zero probability)
        
        # # Target prediction layer (optional, for semi-supervised learning)
        # self.target_predictor = nn.Sequential(
        #     nn.Linear(latent_dim, hidden_dims[-1]),
        #     nn.ReLU(),
        #     nn.Dropout(dropout_rate),
        #     nn.Linear(hidden_dims[-1], target_dim)
        # )
        
        prediction_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            prediction_layers.append(nn.Linear(prev_dim, h_dim))
            prediction_layers.append(nn.BatchNorm1d(h_dim))
            prediction_layers.append(nn.ReLU())
            prediction_layers.append(nn.Dropout(dropout_rate))
            prev_dim = h_dim
        
        # Final prediction layer with non-negative activation
        self.predictor = nn.Sequential(*prediction_layers)
        self.final_pred_layer = nn.Linear(prev_dim, target_dim)
        
        # Initialize parameters
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def encode(self, x):
        # # Concatenate input and target
        # xy = torch.cat([x, y], dim=1)
        # h = self.encoder(xy)
        h=self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        # # Concatenate latent and target
        # zy = torch.cat([z, y], dim=1)
        # h = self.decoder(zy)
        h=self.decoder(z)
        return h
    
    def predict_target(self, z):
        # Predict target from latent representation (for semi-supervised learning)
        # return self.target_predictor(z)
    
        features = self.predictor(z)
        logits = self.final_pred_layer(features)
        
        # Apply softplus for non-negative outputs
        counts = F.softplus(logits)
        return counts
    
    def get_zinb_params(self, h):
        mean = F.softplus(self.mean_layer(h))  # Ensure positive mean
        disp = F.softplus(self.disp_layer(h))  # Ensure positive dispersion
        pi = torch.sigmoid(self.pi_layer(h))   # Probability between 0 and 1
        return mean, disp, pi
    
    def forward(self, x):
        # mu, logvar = self.encode(x, y)
        mu, logvar=self.encode(x)
        z = self.reparameterize(mu, logvar)
        # h = self.decode(z, y)
        h=self.decode(z)
        mean, disp, pi = self.get_zinb_params(h)
        y_pred = self.predict_target(z)
        return mean, disp, pi, mu, logvar, z, y_pred
    
    def zinb_loss(self, x, mean, disp, pi, mu, logvar):
        """
        Compute ZINB loss and KL divergence
        """
        # Negative binomial part
        eps = 1e-8  # For numerical stability
        
        mean = torch.clamp(mean, min=eps, max=1e10)
        disp = torch.clamp(disp, min=eps, max=1e10)
        pi = torch.clamp(pi, min=eps, max=1.0-eps)
        # Zero-inflated part
        zero_loss = -torch.log(pi + (1 - pi) * torch.pow(1 + disp * mean, -1/disp))
        zero_loss = torch.where(x == 0, zero_loss, torch.zeros_like(zero_loss))
        
        # Log probability of observing x under NB distribution
        nb_part = torch.lgamma(x + 1/disp) - torch.lgamma(x + 1) - torch.lgamma(1/disp) \
                  + 1/disp * torch.log(1/disp + eps) \
                  + x * torch.log(mean + eps) \
                  - (x + 1/disp) * torch.log(1/disp + mean + eps)
        
        # Final ZINB loss
        nb_loss = -torch.where(x > 0, torch.log(1 - pi + eps) + nb_part, torch.zeros_like(nb_part))
        
        # Combine zero-inflated and negative binomial components
        zinb_loss = torch.mean(zero_loss + nb_loss)
        
        # KL divergence
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        
        return zinb_loss, kl_loss
    
    def target_prediction_loss(self, y_true, y_pred):
        """
        Compute loss for target prediction
        - MSE loss for continuous targets
        - BCE loss for binary targets
        - CE loss for categorical targets
        """
        # This is a simple MSE loss, modify based on your target type
        return F.mse_loss(y_pred, y_true)
    
    def loss_function(self, x, y, mean, disp, pi, mu, logvar, y_pred, kl_weight=0.1, target_weight=0.5):
        """
        Total loss function with KL weight and target prediction weight
        """
        zinb_loss, kl_loss = self.zinb_loss(x, mean, disp, pi, mu, logvar)
        if y is not None:
            target_loss = self.target_prediction_loss(y, y_pred)
        else:
            target_loss=torch.tensor(0)
        
        total_loss = zinb_loss + kl_weight * kl_loss + target_weight * target_loss
        return total_loss, zinb_loss, kl_loss, target_loss
    
    # def loss_

def setup_tensorboard(params):
    """Set up TensorBoard logging with a unique run directory."""
    # Create timestamp for unique log directory
    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    params=params.copy()
    run_name = f"{params['run_id']}_{current_time}"
    
    # Create log directory
    log_dir = os.path.join("data/logs/", run_name)
    writer = SummaryWriter(log_dir=log_dir)
    
    # Log hyperparameters as text and as hparams
    writer.add_text('Hyperparameters', str(params))
    
    # Save hyperparameters as YAML for reproducibility
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'params.yaml'), 'w') as f:
        yaml.dump(params, f)
    
    # Log hyperparameters using the hparams feature
    # Flatten the nested dict for hparams logging
    flat_params = {}
    for category, category_params in params.items():
        if isinstance(category_params, dict):
            for param_name, param_value in category_params.items():
                # Only log scalar values
                if isinstance(param_value, (int, float, str, bool)):
                    flat_params[f"{category}.{param_name}"] = param_value
    
    # Create a metric dict for hparams
    metric_dict = {
        'hparam/Total_loss': 0,
        'hparam/Recon_loss': 0,
        'hparam/KL_loss': 0,
        'hparam/Target_loss': 0,
        'hparam/Test_loss': 0
    }
    
    # Log hparams
    print(params['hidden_dims'])
    params['hidden_dims']='_'.join([str(x) for x in params['hidden_dims']])
    writer.add_hparams(params, metric_dict)
    
    return writer, log_dir
    
    
def log_model_graph(writer, model, params):
    """Log the model architecture to TensorBoard."""
    # Create a sample input for model graph visualization
    sample_input = torch.randn(1, params['model']['input_channels'], 28, 28)
    sample_input = sample_input.to(params['hardware']['device'])
    
    # Add model graph to TensorBoard
    writer.add_graph(model, sample_input)


# Function to train the model
def train_guided_zinb_vae(model, train_loader, test_loader,val_loader, writer, epochs=100, lr=1e-4, kl_weight=0.1, target_weight=0.5,device_idx='cuda:0'):
    device = torch.device(device_idx if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)
    
    train_losses = []
    test_losses = []
    val_losses=[]
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data = data.to(device)
            target = target.to(device)
            
            optimizer.zero_grad()
            
            mean, disp, pi, mu, logvar, z, y_pred = model(data)
            loss, recon_loss, kl_loss, target_loss = model.loss_function(
                data, target, mean, disp, pi, mu, logvar, y_pred, kl_weight, target_weight
            )
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch: {epoch+1}/{epochs}, Batch: {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}, Recon: {recon_loss.item():.4f}, '
                      f'KL: {kl_loss.item():.4f}, Target: {target_loss.item():.4f}')
                step = epoch * len(train_loader) + batch_idx
                writer.add_scalar('Batch/Loss/Total_loss', loss.item(), step)
                writer.add_scalar('Batch/Loss/Recon_loss', recon_loss.item(), step)
                writer.add_scalar('Batch/Loss/KL_loss', kl_loss.item(), step)
                writer.add_scalar('Batch/Loss/Target_loss', target_loss.item(), step)
        
                # for name, param in model.named_parameters():
                #         if param.grad is not None:
                #             writer.add_histogram(f'Gradients/{name}', param.grad.data, step)
                #             writer.add_histogram(f'Weights/{name}', param.data, step)
                            
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Evaluation
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for data, target in test_loader:
                data = data.to(device)
                target = target.to(device)
                
                mean, disp, pi, mu, logvar, z, y_pred = model(data)
                
                loss, _, _, _ = model.loss_function(
                    data, target, mean, disp, pi, mu, logvar, y_pred, kl_weight, target_weight
                )
                
                test_loss += loss.item()
        
        avg_test_loss = test_loss / len(test_loader)
        test_losses.append(avg_test_loss)
    
    
        # Evaluation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(device)
                target = target.to(device)
                
                mean, disp, pi, mu, logvar, z, y_pred = model(data)
                
                loss, _, _, _ = model.loss_function(
                    data, target, mean, disp, pi, mu, logvar, y_pred, kl_weight, target_weight
                )
                
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        print(f'Epoch: {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}, Validation Loss: {avg_val_loss:.4f}')
        
        # Learning rate scheduler
        scheduler.step(avg_test_loss)
        writer.add_scalar('Epoch/Loss/Total_loss', avg_train_loss, epoch)
        writer.add_scalar('Epoch/Loss/Test_loss', avg_test_loss, epoch)
        writer.add_scalar('Epoch/Loss/Val_loss', avg_val_loss, epoch)
     
    return train_losses, test_losses



# Function to train the model
def train_freeze_zinb_vae(model, train_freeze_loader, test_freeze_loader, device_idx,epochs=100, lr=1e-4, kl_weight=0.1, target_weight=0):
    device = torch.device(device_idx if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Assuming 'guided_vae' is your full model with encoder, decoder and prediction_head
    # Freeze the prediction head
    for param in model.predictor.parameters():
        param.requires_grad = False
        
    # Keep encoder and decoder trainable
    for param in model.encoder.parameters():
        param.requires_grad = True
        
    for param in model.decoder.parameters():
        param.requires_grad = True

    # Then train with new data
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    
    
    # optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)
    
    train_losses = []
    test_losses = []
    
    epoch=0
    while epoch < epochs:
        # Training
        model.train()
        train_loss = 0
        for batch_idx, (data) in enumerate(train_freeze_loader):

            data = data[0].to(device)
            
            optimizer.zero_grad()
            
            mean, disp, pi, mu, logvar, z, y_pred = model(data)
            loss, recon_loss, kl_loss, target_loss = model.loss_function(
                data, None, mean, disp, pi, mu, logvar, y_pred, kl_weight=kl_weight, target_weight=target_weight,
            )

            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch: {epoch+1}/{epochs}, Batch: {batch_idx}/{len(train_freeze_loader)}, '
                      f'Loss: {loss.item():.4f}, Recon: {recon_loss.item():.4f}, '
                      f'KL: {kl_loss.item():.4f}, Target: {target_loss.item():.4f}')
                
            if recon_loss>kl_loss and kl_loss <0.5 and epoch>5:
                print('Reconstruction loss larger than kl loss, early stopping...')
                epoch=epochs
                break
                            
        avg_train_loss = train_loss / len(train_freeze_loader)
        train_losses.append(avg_train_loss)
        
        # Evaluation
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for data in test_freeze_loader:
                data = data[0].to(device)
                # target = target.to(device)
                
                mean, disp, pi, mu, logvar, z, y_pred = model(data)
                
                loss, _, _, _ = model.loss_function(
                    data, None, mean, disp, pi, mu, logvar, y_pred, kl_weight=kl_weight, target_weight=target_weight
                )
                
                test_loss += loss.item()
        
        avg_test_loss = test_loss / len(test_freeze_loader)
        test_losses.append(avg_test_loss)
    
        # Learning rate scheduler
        scheduler.step(avg_test_loss)
        epoch+=1

    return train_losses, test_losses


# Example usage with data preparation
def prepare_freeze_data(X,input_dim=19952, batch_size=128, test_size=0.2):
    
    # If X and Y are pandas DataFrames, convert to numpy arrays first
    if hasattr(X, 'values'):
        X = X.values
    
    # Ensure X and Y are correctly oriented (samples x features)
    # Your X shape should be (4388, 19952) - 4388 samples, 19952 features
    if X.shape[1] != input_dim:
        X = X.T  # Transpose if needed
    
        
    # Print shapes for debugging
    print(f"X shape before split: {X.shape}")
    
    if test_size >0:
        # Split data into train and test
        X_train, X_test = train_test_split(X, test_size=test_size, random_state=42)
        
        print(f"X_train shape: {X_train.shape}")
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        X_test_tensor = torch.FloatTensor(X_test)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor)
        test_dataset = TensorDataset(X_test_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, test_loader
    else:
        
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X)
        
        # Create data loaders
        train_dataset = TensorDataset(X_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        return train_loader


# Example usage with data preparation
def prepare_guided_data(X, Y,input_dim=19952, batch_size=128, test_size=0.2):
    
    # If X and Y are pandas DataFrames, convert to numpy arrays first
    if hasattr(X, 'values'):
        X = X.values
    if hasattr(Y, 'values'):
        Y = Y.values
    
    # Ensure X and Y are correctly oriented (samples x features)
    # Your X shape should be (4388, 19952) - 4388 samples, 19952 features
    if X.shape[1] != input_dim:
        X = X.T  # Transpose if needed
    
    # Make sure Y has the right shape for your use case
    # If Y is gene expression data with same dimension as X
    if Y.shape[1] != X.shape[1]:
        Y = Y.T  # Transpose if needed
        
    # Print shapes for debugging
    print(f"X shape before split: {X.shape}")
    print(f"Y shape before split: {Y.shape}")
    
    if test_size >0:
        # Split data into train and test
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
        
        print(f"X_train shape: {X_train.shape}")
        print(f"Y_train shape: {Y_train.shape}")
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        Y_train_tensor = torch.FloatTensor(Y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        Y_test_tensor = torch.FloatTensor(Y_test)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, Y_test_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, test_loader
    else:
        
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X)
        Y_tensor = torch.FloatTensor(Y)
        
        # Create data loaders
        train_dataset = TensorDataset(X_tensor, Y_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        return train_loader


# Example hyperparameters for a guided model
def get_recommended_guided_hyperparameters(input_dim=19939, target_dim=19939):
    print(input_dim,target_dim)
    hyperparams = {
        'input_dim': input_dim,
        'target_dim': target_dim,           # Dimension of target/label
        'hidden_dims': [512, 256],    # Multiple layers with decreasing dimensions
        'latent_dim': 64,                   # Dimensionality of the latent space
        'dropout_rate': 0.2,                # Dropout rate for regularization
        'batch_size': 128,                  # Batch size for training
        'learning_rate': 1e-3,              # Initial learning rate
        'epochs': 30,                      # Number of training epochs
        'kl_weight': 0.1,                   # Weight of the KL divergence term
        'target_weight': 0.7,               # Weight of target prediction loss
        'run_id':'features_19939'
    }
    return hyperparams

# Main function to run the guided model
def run_freeze_zinb_vae(model,X,device_idx, hyperparams=None):
    if hyperparams is None:
        hyperparams = get_recommended_guided_hyperparameters(input_dim=X.shape[1], target_dim=X.shape[1])
        
    # Prepare data
    train_loader, test_loader = prepare_freeze_data(
        X,
        batch_size=hyperparams['batch_size'], 
        input_dim=hyperparams['input_dim'],
        test_size=0.2
    )
    
    # Train model
    train_losses, test_losses = train_freeze_zinb_vae(
        model, 
        train_loader, 
        test_loader,
        device_idx,
        epochs=hyperparams['epochs'],
        lr=hyperparams['learning_rate'],
        kl_weight=hyperparams['kl_weight'],
        target_weight=hyperparams['target_weight']
    )
    
    return model, train_losses, test_losses

# Main function to run the guided model
def run_guided_zinb_vae(X, Y, X_val,Y_val, hyperparams=None,device_idx='cuda:0',finetune=None):
    if hyperparams is None:
        hyperparams = get_recommended_guided_hyperparameters(input_dim=X.shape[1], target_dim=Y.shape[1])
        
    writer,log_dir=setup_tensorboard(hyperparams)
    print(log_dir)
    # Prepare data
    train_loader, test_loader = prepare_guided_data(
        X, Y, 
        batch_size=hyperparams['batch_size'], 
        input_dim=hyperparams['input_dim'],
        test_size=0.2
    )
    validate_loader=prepare_guided_data(
        X_val, Y_val, 
        batch_size=hyperparams['batch_size'], 
        input_dim=hyperparams['input_dim'],
        test_size=-1
    )
    
    # Initialize model
    if finetune is None:
        model = GuidedZINBVAE(
            input_dim=hyperparams['input_dim'],
            target_dim=hyperparams['target_dim'],
            hidden_dims=hyperparams['hidden_dims'],
            latent_dim=hyperparams['latent_dim'],
            dropout_rate=hyperparams['dropout_rate']
        )
    else:
        model=torch.load(finetune)
    
    # Train model
    train_losses, test_losses = train_guided_zinb_vae(
        model, 
        train_loader, 
        test_loader,
        validate_loader,
        writer,
        epochs=hyperparams['epochs'],
        lr=hyperparams['learning_rate'],
        kl_weight=hyperparams['kl_weight'],
        target_weight=hyperparams['target_weight'],
        device_idx=device_idx
    )
    
    return model, train_losses, test_losses


def predict_integer_counts(model, X,device_idx):
    """
    Use the trained model to predict integer counts for new data
    
    Args:
        model: Trained ZINBVAE_WithIntegerPrediction model
        X: New input data (numpy array or pandas DataFrame)
        
    Returns:
        numpy.ndarray: Predicted integer counts
    """
    device =  torch.device(device_idx if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # Convert input if needed
    if hasattr(X, 'values'):
        X = X.values.astype(np.float32)
    
    X_tensor = torch.FloatTensor(X).to(device)
    
    # Batch processing
    batch_size = 128
    num_samples = X_tensor.shape[0]
    num_batches = int(np.ceil(num_samples / batch_size))
    
    all_predictions = []
    
    with torch.no_grad():
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, num_samples)
            
            batch_X = X_tensor[start_idx:end_idx]
            
            # Get latent representation
            mu, logvar = model.encode(batch_X)
            z = model.reparameterize(mu, logvar)
            
            # Predict counts (returns non-negative values)
            y_pred = model.predict_target(z)
            
            # Convert to integers by rounding
            y_pred_int = torch.round(y_pred)
            
            all_predictions.append(y_pred_int.cpu().numpy())
    
    # Concatenate batches
    predictions = np.concatenate(all_predictions, axis=0)
    
    return predictions.astype(np.int32)  # Ensure integer type

def train_custom(model,raw_counts,device_idx,matched=False):
    if not matched:
        refined_features=pd.read_csv('data/features_refined.txt',header=None).values.flatten()
        raw_counts=raw_counts.loc[:,refined_features]
        
    model=model.to(device_idx)
    return run_freeze_zinb_vae(model,raw_counts,device_idx, hyperparams=None)    

if __name__=='__main__':
    if len(sys.argv)>=3:
        df=pd.read_csv(sys.argv[1],sep='\t')
        finetune=sys.argv[2]
    else:
        df=pd.read_csv('data/collated.csv',sep='\t')
        finetune=None
    df_X=df.source_values.str.split(',', expand=True).astype(int)
    df_Y=df.target_values.str.split(',', expand=True).astype(int)
    features=pd.read_csv('data/features.txt', header=None).values.flatten()
    refined_features=pd.read_csv('data/features_refined.txt',header=None).values.flatten()
    df_X.columns=features
    df_Y.columns=features

    df_X=df_X.loc[:,refined_features]
    df_Y=df_Y.loc[:,refined_features]  
    # df_X=df_X.loc[:,~df_X.columns.str.contains('MT-')]
    # df_Y=df_Y.loc[:,~df_Y.columns.str.contains('MT-')]
    print(df_X.shape)
    print(df_Y.shape)
    
    df_val=pd.concat([pd.read_csv('data/cases/Nuc_RM101_2.raw.tsv.gz_extracted_counts.csv',sep='\t'),pd.read_csv('data/cases/24samples_8-CST-0892.h5_extracted_counts.csv',sep='\t')])
    df_X_val=df.source_values.str.split(',', expand=True).astype(int)
    df_Y_val=df.target_values.str.split(',', expand=True).astype(int)
    features=pd.read_csv('data/features.txt', header=None).values.flatten()
    df_X_val.columns=features
    df_Y_val.columns=features
    
    df_X_val=df_X_val.loc[:,refined_features]
    df_Y_val=df_Y_val.loc[:,refined_features]   
    # df_X_val=df_X_val.loc[:,~df_X_val.columns.str.contains('MT-')]
    # df_Y_val=df_Y_val.loc[:,~df_Y_val.columns.str.contains('MT-')]    
    print(df_X_val.shape)
    print(df_Y_val.shape)
    
    model,train_loss,test_loss=run_guided_zinb_vae(df_X,df_Y,df_X_val,df_Y_val,device_idx='cuda:7',finetune=finetune)
    # predict_and_compare_scatter(model,device_idx='cuda:5')
    hyperparameters=get_recommended_guided_hyperparameters(input_dim=df_X.shape[1], target_dim=df_Y.shape[1])
    hidden_space='-'.join([str(x) for x in hyperparameters['hidden_dims']])
    
    if finetune is None:
        model_save_path=f'data/model_{hyperparameters["input_dim"]}_{hyperparameters["latent_dim"]}_{hidden_space}_{hyperparameters["target_weight"]}_{hyperparameters["epochs"]}.pt'
    else:
        model_save_path=f'data/model_{hyperparameters["input_dim"]}_{hyperparameters["latent_dim"]}_{hidden_space}_{hyperparameters["target_weight"]}_{hyperparameters["epochs"]}_finetune.pt'
    torch.save(model,model_save_path)
    print(f'model saved: {model_save_path}')