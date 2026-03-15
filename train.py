# AI CITATION: Built with assistance from Claude by Anthropic (claude.ai)
# All algorithms (minimax, alpha-beta, neural network) are standard CS techniques

import chess
import chess.pgn
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

def board_to_tensor(board):
    tensor = np.zeros(768, dtype=np.float32)
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            color_offset = 0 if piece.color == chess.WHITE else 6
            piece_idx = piece.piece_type - 1 
            idx = (color_offset + piece_idx) * 64 + square
            tensor[idx] = 1.0
    return tensor

class ChessEvaluator(nn.Module):
    def __init__(self):
        super(ChessEvaluator, self).__init__()
        self.fc1 = nn.Linear(768, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.tanh(self.fc3(x))
        return x

def parse_games(pgn_path, max_games=200000):
    data = []
    with open(pgn_path, 'r') as pgn:
        games_parsed = 0
        while games_parsed < max_games:
            game = chess.pgn.read_game(pgn)
            if game is None:
                break
            
            result = game.headers.get("Result", "*")
            if result == "1-0":
                label = 1.0
            elif result == "0-1":
                label = -1.0
            else:
                label = 0.0
                
            board = game.board()
            for move in game.mainline_moves():
                board.push(move)
                features = board_to_tensor(board)
                data.append((features, label))
                
            games_parsed += 1
            if games_parsed % 1000 == 0:
                print(f"Parsed {games_parsed} games.")
                
    return data

def train():
    device = torch.device('mps' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = ChessEvaluator().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    pgn_path = "matches.pgn"
    print("Parsing games...")
    try:
        data = parse_games(pgn_path, max_games=50000)
    except FileNotFoundError:
        print(f"Error: dataset {pgn_path} not found. Ensure it exists to train.")
        # Ensure model.pt exists even if training fails to run
        torch.save(model.state_dict(), "model.pt")
        print("Generated a randomly initialized model.pt")
        return
        
    if not data:
        print("No data extracted. Aborting training.")
        torch.save(model.state_dict(), "model.pt")
        return

    features_list, labels_list = zip(*data)
    features_np = np.array(features_list)
    labels_np = np.array(labels_list, dtype=np.float32).reshape(-1, 1)
    
    batch_size = 256
    epochs = 10
    dataset_size = len(features_np)
    
    print(f"Starting training on {dataset_size} positions...")
    
    for epoch in range(epochs):
        indices = np.random.permutation(dataset_size)
        features_np = features_np[indices]
        labels_np = labels_np[indices]
        
        epoch_loss = 0.0
        batches = 0
        
        for i in range(0, dataset_size, batch_size):
            batch_f = features_np[i:i+batch_size]
            batch_l = labels_np[i:i+batch_size]
            
            x = torch.tensor(batch_f).to(device)
            y = torch.tensor(batch_l).to(device)
            
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            batches += 1
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/batches:.4f}")
        
    torch.save(model.state_dict(), "model.pt")
    print("Training complete. model.pt saved.")

if __name__ == "__main__":
    train()
