# main.py
import multiprocessing
from chess_ui import ChessUI
# Make sure to import SmartBot from bots.py
from bots import RandomBot, PacifistBot, HumanPlayer, FreezerBot, CrasherBot, SmartBot
from secure_bot import SecureBotWrapper
from my_bot import NeuralBot

if __name__ == "__main__":
    multiprocessing.freeze_support()
    
    print("--- CHESS TOURNAMENT MODE ---")
    print("1. Bot vs Bot (Pacifist vs SmartBot)")
    print("2. Human vs Bot (You vs SmartBot)")
    print("3. Human vs Human")
    print("4. Bot vs Bot (NeuralBot vs SmartBot)")
    print("5. Human vs Bot (You vs NeuralBot)")
    
    choice = input("Select Mode (1, 2, 3, 4, or 5): ")

    if choice == "2":
        player1 = HumanPlayer("You")
        # We wrap SmartBot to keep the UI responsive while it thinks
        player2 = SecureBotWrapper(SmartBot, "Gemini SmartBot")
        
    elif choice == "3": # <--- FIXED: changed 'if' to 'elif'
        player1 = HumanPlayer("Player1")
        player2 = HumanPlayer("Player2")
        
    elif choice == "4":
        player1 = SecureBotWrapper(NeuralBot, "NeuralBot")
        player2 = SecureBotWrapper(SmartBot, "Gemini SmartBot")

    elif choice == "5":
        player1 = HumanPlayer("You")
        player2 = SecureBotWrapper(NeuralBot, "NeuralBot")

    else:
        # Default: Watch two bots fight
        player1 = SecureBotWrapper(PacifistBot, "Pacifist Bot")
        player2 = SecureBotWrapper(SmartBot, "Gemini SmartBot")

    # Launch the game
    ui = ChessUI(white_bot=player1, black_bot=player2)
    ui.run()