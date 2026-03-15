# AI CITATION: Built with assistance from Claude by Anthropic (claude.ai)
# All algorithms (minimax, alpha-beta, neural network) are standard CS techniques

import chess
import torch
import torch.nn as nn
import numpy as np
import os
from chess_player import ChessPlayer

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

class NeuralBot(ChessPlayer):
    def __init__(self, name="NeuralBot"):
        super().__init__(name)
        self.model = ChessEvaluator()
        
        # Load weights
        model_path = os.path.join(os.path.dirname(__file__), "model.pt")
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
            
        self.model.eval()
        self.transposition_table = {}
        self.killer_moves = {}

    def evaluate_batch(self, boards):
        if not boards:
            return []
            
        tensors = []
        for board in boards:
            tensors.append(board_to_tensor(board))
            
        with torch.no_grad():
            x = torch.tensor(np.array(tensors))
            scores = self.model(x).squeeze().tolist()
            
        if isinstance(scores, float):
            scores = [scores]
            
        # Adjust for side to move
        for i, board in enumerate(boards):
            if board.turn == chess.BLACK:
                scores[i] = -scores[i]
                
        return scores

    def order_moves(self, board, moves, depth):
        # 1. First Pass: Fast heuristics
        move_scores = []
        quiet_moves = []
        for move in moves:
            score = 0
            is_quiet = True
            
            if board.is_capture(move):
                score += 1000
                is_quiet = False
            if board.gives_check(move):
                score += 500
                is_quiet = False
                
            killers = self.killer_moves.get(depth, [])
            if move in killers:
                score += 100
                
            move_scores.append((move, score))
            if is_quiet:
                quiet_moves.append(move)
                
        # 2. Second Pass: Batch neural net evaluation for quiet moves if at root or shallow depth
        # This gives us a much better move ordering than just evaluating one by one later
        if depth >= 2 and quiet_moves:
            test_boards = []
            for move in quiet_moves:
                test_board = board.copy()
                test_board.push(move)
                test_boards.append(test_board)
                
            # Batch evaluate all quiet moves at once
            nn_scores = self.evaluate_batch(test_boards)
            
            # Map scores back to moves
            quiet_scores = {move: score for move, score in zip(quiet_moves, nn_scores)}
            
            # Update scores vector
            for i, (m, s) in enumerate(move_scores):
                if m in quiet_scores:
                    # Small weight so it doesn't override tactical captures
                    move_scores[i] = (m, s + (quiet_scores[m] * 0.1))

        # Sort moves by score (highest first)
        move_scores.sort(key=lambda x: x[1], reverse=True)
        return [m[0] for m in move_scores]

    def quiescence(self, board, alpha, beta):
        # For quiescence, we just evaluate the single board
        stand_pat = self.evaluate_batch([board])[0]
        
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
            
        for move in board.legal_moves:
            if board.is_capture(move):
                board.push(move)
                score = -self.quiescence(board, -beta, -alpha)
                board.pop()
                
                if score >= beta:
                    return beta
                if score > alpha:
                    alpha = score
                    
        return alpha

    def minimax(self, board, depth, alpha, beta, maximising=True):
        fen = board.fen()
        if fen in self.transposition_table:
            cached_depth, cached_score = self.transposition_table[fen]
            if cached_depth >= depth:
                return cached_score

        if board.is_checkmate():
            return -10000

        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        if depth == 0:
            return self.quiescence(board, alpha, beta)

        moves = list(board.legal_moves)
        ordered_moves = self.order_moves(board, moves, depth)
        
        best_score = -float('inf')

        for move in ordered_moves:
            board.push(move)
            score = -self.minimax(board, depth - 1, -beta, -alpha, not maximising)
            board.pop()

            if score >= beta:
                if depth not in self.killer_moves:
                    self.killer_moves[depth] = []
                if move not in self.killer_moves[depth]:
                    self.killer_moves[depth].insert(0, move)
                    self.killer_moves[depth] = self.killer_moves[depth][:2]
                self.transposition_table[fen] = (depth, beta)
                return beta

            if score > alpha:
                alpha = score

            if score > best_score:
                best_score = score

        self.transposition_table[fen] = (depth, alpha)
        return alpha

    def best_move(self, board):        
        self.transposition_table.clear()
        best_overall_move = None
        
        for depth in range(1, 6):
            alpha = -float('inf')
            beta = float('inf')
            
            moves = list(board.legal_moves)
            if not moves:
                return None
                
            ordered_moves = self.order_moves(board, moves, depth)
            if not ordered_moves:
                return None
                
            best_move_for_depth = ordered_moves[0]
            best_score = -float('inf')
            
            for move in ordered_moves:
                board.push(move)
                score = -self.minimax(board, depth - 1, -beta, -alpha, not board.turn)
                board.pop()
                
                if score > best_score:
                    best_score = score
                    best_move_for_depth = move
                    
                if score > alpha:
                    alpha = score
                    
            best_overall_move = best_move_for_depth
                
        return best_overall_move

    def make_move(self, board):
        return self.best_move(board)

