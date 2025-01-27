# kilde: https://towardsdatascience.com/reinforcement-learning-implement-tictactoe-189582bea542

import numpy as np
import pickle

BOARD_ROWS = 3
BOARD_COLS = 3

class State:
    def __init__(self, player1, player2):
        self.board = np.zeros((BOARD_ROWS, BOARD_COLS))
        self.player1 = player1
        self.player2 = player2
        self.isEnd = False
        self.boardHash = None
        self.playerSymbol = 1

    def getHash(self):
        self.boardHash = str(self.board.reshape(BOARD_COLS * BOARD_ROWS))
        return self.boardHash
    
    def availablePositions(self):
        positions = []
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                if self.board[i, j] == 0:
                    positions.append((i, j))
        return positions
    
    def updateState(self, position):
        self.board[position] = self.playerSymbol
        self.playerSymbol = -1 if self.playerSymbol == 1 else 1

    def winner(self):
        for i in range(BOARD_ROWS):
            if sum(self.board[i, :]) == 3:
                self.isEnd = True
                return 1
            if sum(self.board[i, :]) == -3:
                self.isEnd
                return -1
            
        for i in range(BOARD_COLS):
            if sum(self.board[:, i]) == 3:
                self.isEnd
                return 1
            if sum(self.board[:, i]) == -3:
                self.isEnd
                return -1
        
        diagonal_sum1 = sum([self.board[i, i] for i in range (BOARD_COLS)])
        diagonal_sum2 = sum([self.board[i, BOARD_COLS - i - 1] for i in range(BOARD_COLS)])
        diagonal_sum = max(abs(diagonal_sum1), abs(diagonal_sum2))
        if diagonal_sum == 3:
            self.isEnd = True
            if diagonal_sum1 == 3 or diagonal_sum2 == 3:
                return 1
            else:
                return -1
            
        if len(self.availablePositions()) == 0:
            self.isEnd = True
            return 0
        
        self.isEnd = False
        return None
    
    def giveReward(self):
        result = self.winner()
        if result == 1:
            self.player1.feedReward(1)
            self.player2.feedReward(0)
        elif result == -1:
            self.player1.feedReward(0)
            self.player2.feedReward(1)
        else:
            self.player1.feedReward(0.1)
            self.player2.feedReward(0.5)

    def play(self, rounds=100):
        for i in range(rounds):
            if i % 1000 == 0:
                print("Round {}".format(i))
            while not self.isEnd:
                positions = self.availablePositions()
                player1_action = self.player1.chooseAction(positions, self.board, self.playerSymbol)
                self.updateState(player1_action)
                board_hash = self.getHash()
                self.player1.addState(board_hash)

                win = self.winner()
                if win is not None:
                    self.giveReward()
                    self.player1.reset()
                    self.player2.reset()
                    self.reset()
                    break

                else:
                    positions = self.availablePositions()
                    player2_action = self.player2.chooseAction(positions, self.board, self.playerSymbol)
                    self.updateState(player2_action)
                    board_hash = self.getHash()
                    self.player2.addState(board_hash)

                    win = self.winner()
                    if win is not None:
                        self.giveReward()
                        self.player1.reset()
                        self.player2.reset()
                        self.reset()
                        break

    def play2(self):
        while not self.isEnd:
            positions = self.availablePositions()
            player1_action = self.player1.chooseAction(positions, self.board, self.playerSymbol)
            self.updateState(player1_action)
            self.showBoard()
            # check board status if it is end
            win = self.winner()
            if win is not None:
                if win == 1:
                    print(self.player1.name, "wins!")
                else:
                    print("tie!")
                self.reset()
                break

            else:
                # Player 2
                positions = self.availablePositions()
                player2_action = self.player2.chooseAction(positions)

                self.updateState(player2_action)
                self.showBoard()
                win = self.winner()
                if win is not None:
                    if win == -1:
                        print(self.player2.name, "wins!")
                    else:
                        print("tie!")
                    self.reset()
                    break

    def reset(self):
        self.board = np.zeros((BOARD_ROWS, BOARD_COLS))
        self.boardHash = None
        self.isEnd = False
        self.playerSymbol = 1

    def showBoard(self):
        for i in range(0, BOARD_ROWS):
            print('-------------')
            out = '| '
            for j in range(0, BOARD_COLS):
                if self.board[i, j] == 1:
                    token = 'x'
                if self.board[i, j] == -1:
                    token = 'o'
                if self.board[i, j] == 0:
                    token = ' '
                out += token + ' | ' # type: ignore
            print(out)
        print('-------------')

class Player:
    def __init__(self, name, exploration_rate=0.3):
        self.name = name
        self.states = []
        self.learning_rate = 0.2
        self.exploration_rate = exploration_rate
        self.decay_gamma = 0.9
        self.states_value = {}

    def getHash(self, board):
        boardHash = str(board.reshape(BOARD_COLS * BOARD_ROWS))
        return boardHash

    def chooseAction(self, positions, current_board, symbol):
        if np.random.uniform(0, 1) <= self.exploration_rate:
            index = np.random.choice(len(positions))
            action = positions[index]
        else:
            value_max = -999
            for p in positions:
                next_board = current_board.copy()
                next_board[p] = symbol
                next_boardHash = self.getHash(next_board)
                value = 0 if self.states_value.get(next_boardHash) is None else self.states_value.get(next_boardHash)
                if value >= value_max: # type: ignore
                    value_max = value
                    action = p
        return action
    
    def feedReward(self, reward):
        for st in reversed(self.states):
            if self.states_value.get(st) is None:
                self.states_value[st] = 0
            self.states_value[st] += self.learning_rate * (self.decay_gamma * reward - self.states_value[st])
            reward = self.states_value[st]

    def addState(self, state):
        self.states.append(state)
    
    def reset(self):
        self.states = []

    def savePolicy(self):
        fw = open('TicTacToe/policy_' + str(self.name), 'wb')
        pickle.dump(self.states_value, fw)
        fw.close()

    def loadPolicy(self, file):
        fr = open(file, 'rb')
        self.states_value = pickle.load(fr)
        fr.close()

class HumanPlayer:
    def __init__(self, name):
        self.name = name
    
    def chooseAction(self, positions):
        while True:
            row = int(input("Input your action row:"))
            col = int(input("Input you action col:"))
            action = (row, col)
            if action in positions:
                return action
    
    def addState(self, state):
        pass

    def feedReward(self, reward):
        pass

    def reset(self):
        pass

if __name__ == "__main__":
    # player1 = Player("Player 1")
    # player2 = Player("Player 2")

    # state = State(player1, player2)
    # print("training...")
    # state.play(50000)

    # player1.savePolicy()
    # player2.savePolicy()

    player1 = Player("computer", exploration_rate=0)
    player1.loadPolicy("TicTacToe/policy_Player 1")

    player2 = HumanPlayer("human")

    state = State(player1, player2)
    state.play2()