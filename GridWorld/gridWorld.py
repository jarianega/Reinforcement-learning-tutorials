# kilde: https://towardsdatascience.com/reinforcement-learning-implement-grid-world-from-scratch-c5963765ebff

import numpy as np

BOARD_ROWS = 3
BOARD_COLS = 4
WIN_STATE = (0, 3)
LOSE_STATE = (1, 3)
START = (2, 0)
DETERMINISTIC = True

class State:
    def __init__(self, state=START):
        self.board = np.zeros([BOARD_ROWS, BOARD_COLS])
        self.board[1, 1] = -1
        self.state = state
        self.determine = DETERMINISTIC

    def giveReward(self):
        if self.state == WIN_STATE:
            return 1
        elif self.state == LOSE_STATE:
            return -1
        else:
            return 0
        
    def isEndFunc(self):
        return self.state == WIN_STATE or self.state == LOSE_STATE
    
    def nextPosition(self, action):
        """
        action: up, down, left, right
        --------------
        0 | 1 | 2 | 3|
        1 |
        2 |
        return next position
        """

        if self.determine:
            if action == "up":
                nextState = (self.state[0] - 1, self.state[1])
            elif action == "down":
                nextState = (self.state[0] + 1, self.state[1])
            elif action == "left":
                nextState = (self.state[0], self.state[1] - 1)
            else:
                nextState = (self.state[0], self.state[1] + 1)

            if (nextState[0] >= 0) and (nextState[0] <= 2):
                if(nextState[1] >= 0) and (nextState[1] <= 3):
                    if nextState != (1, 1):
                        return nextState
            
            return self.state
        
    def showBoard(self):
        self.board[self.state] = 1
        for i in range(0, BOARD_ROWS):
            print('------------------')
            out = '| '
            for j in range(0, BOARD_COLS):
                if self.board[i, j] == 1:
                    token = '*'
                if self.board[i, j] == -1:
                    token = 'z'
                if self.board[i, j] == 0:
                    token = '0'
                out += token + ' | ' # type: ignore
            print(out)
        print('------------------')

class Agent:
    def __init__(self):
        self.states = []
        self.actions = ["up", "down", "left", "right"]
        self.State = State()
        self.learning_rate = 0.2
        self.exploration_rate = 0.3

        self.state_values = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                self.state_values[(i, j)] = 0
    
    def play(self, rounds=10):
        i = 0
        while i < rounds:
            if self.State.isEndFunc():
                reward = self.State.giveReward()
                self.state_values[self.State.state] = reward
                print("Game End Reward", reward)
                for s in reversed(self.states):
                    reward = self.state_values[s] + self.learning_rate * (reward - self.state_values[s])
                    self.state_values[s] = round(reward, 3)
                self.reset()
                i += 1
            else:
                action = self.chooseAction()
                self.states.append(self.State.nextPosition(action))
                print("current position {} action {}".format(self.State.state, action))
                self.State = self.takeAction(action)
                print("next state", self.State.state)
                print("------------------------")

    def chooseAction(self):
        max_next_reward = 0
        action = ""

        if np.random.uniform(0, 1) <= self.exploration_rate:
            action = np.random.choice(self.actions)
        else:
            for a in self.actions:
                next_reward = self.state_values[self.State.nextPosition(a)]
                if next_reward >= max_next_reward:
                    action = a
                    max_next_reward = next_reward
        return action
    
    def takeAction(self, action):
        position = self.State.nextPosition(action)
        return State(state=position)
    
    def reset(self):
        self.states = []
        self.State = State()

    def showValues(self):
        for i in range(0, BOARD_ROWS):
            print('--------------------------------')
            out = '| '
            for j in range(0, BOARD_COLS):
                out += str(self.state_values[(i, j)]).ljust(6) + ' | '
            print(out)
        print('--------------------------------')

if __name__ == "__main__":
    ag = Agent()
    ag.play(50)
    print(ag.showValues())