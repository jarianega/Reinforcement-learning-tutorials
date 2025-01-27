# kilde: https://towardsdatascience.com/implement-grid-world-with-q-learning-51151747b455

import numpy as np

BOARD_ROWS = 3
BOARD_COLS = 4
WIN_STATE = (0, 3)
LOSE_STATE = (1, 3)
START = (2, 0)
DETERMINISTIC = False
GAMES_WON = 0

class State:
    def __init__(self, state=START):
        self.board = np.zeros([BOARD_ROWS, BOARD_COLS])
        self.board[1, 1] = -1
        self.state = state
        self.determine = DETERMINISTIC

    def give_reward(self):
        if self.state == WIN_STATE:
            return 1
        elif self.state == LOSE_STATE:
            return -1
        else:
            return 0
        
    def is_end(self):
        return self.state == WIN_STATE or self.state == LOSE_STATE

    def choose_action_probability(self, action):
        if action == "up":
            return np.random.choice(["up", "left", "right"], p=[0.8, 0.1, 0.1])
        if action == "down":
            return np.random.choice(["down", "left", "right"], p=[0.8, 0.1, 0.1])
        if action == "left":
            return np.random.choice(["left", "up", "down"], p=[0.8, 0.1, 0.1])
        if action == "right":
            return np.random.choice(["right", "up", "down"], p=[0.8, 0.1, 0.1])
    
    def next_position(self, action):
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
                next_state = (self.state[0] - 1, self.state[1])
            elif action == "down":
                next_state = (self.state[0] + 1, self.state[1])
            elif action == "left":
                next_state = (self.state[0], self.state[1] - 1)
            else:
                next_state = (self.state[0], self.state[1] + 1)
            self.determine = False
        else:
            action = self.choose_action_probability(action)
            self.determine = True
            next_state = self.next_position(action)
        
        if (next_state[0] >= 0) and (next_state[0] <= 2):
            if(next_state[1] >= 0) and (next_state[1] <= 3):
                if next_state != (1, 1):
                    return next_state
        return self.state
        
    def show_board(self):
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
        self.state = State()
        self.learning_rate = 0.2
        self.exploration_rate = 0.3
        self.decay_gamma = 0.9

        self.q_values = {}
        for i in range(BOARD_ROWS):
            for j in range(BOARD_COLS):
                self.q_values[(i, j)] = {}
                for a in self.actions:
                    self.q_values[(i, j)][a] = 0


    def play(self, rounds=10):
        i = 0
        while i < rounds:
            if self.state.is_end():
                reward = self.state.give_reward()
                print("Game End Reward", reward)
                global GAMES_WON
                if reward == 1:
                    GAMES_WON += 1
                
                state, action = self.states[-1]
                current_q_value = self.q_values[state][action]
                new_q_value = current_q_value + self.learning_rate * (reward - current_q_value)
                self.q_values[state][action] = round(new_q_value, 3)
                
                self.reset()
                i += 1
            else:
                current_state = self.state.state
                action = self.choose_action()
                next_state = self.state.next_position(action)
                reward = 0
                self.states.append((current_state, action))
                print("current position {} action {}".format(current_state, action))
                
                current_q_value = self.q_values[current_state][action]
                max_future_q = max(self.q_values[next_state].values())
                new_q_value = current_q_value + self.learning_rate * (reward + self.decay_gamma * max_future_q - current_q_value)
                self.q_values[self.state.state][action] = round(new_q_value, 3)
                
                self.state = self.take_action(action)
                print("next state", self.state.state)
                print("------------------------")

    def choose_action(self):
        max_next_reward = -1
        action = ""

        if np.random.uniform(0, 1) <= self.exploration_rate:
            action = np.random.choice(self.actions)
        else:
            for a in self.actions:
                current_position = self.state.state
                next_reward = self.q_values[current_position][a]
                if next_reward >= max_next_reward:
                    action = a
                    max_next_reward = next_reward
    
        return str(action)
    
    def take_action(self, action):
        position = self.state.next_position(action)
        return State(state=position)
    
    def reset(self):
        self.states = []
        self.state = State()

if __name__ == "__main__":
    ag = Agent()
    print("inital Q-values ... \n")
    print(ag.q_values)

    ag.play(5000)
    print("latest Q-values ... \n")
    print(ag.q_values)

    print("Win percentage: ")
    print(GAMES_WON / 5000 * 100)

# fra linje 141:
    #  if action == "":
    #         raise ValueError("Action is not selected properly. It is empty. State: {}, self actions: {}, action: {}, q-values: {}, states: {}".format(self.state.state, self.actions, action, self.q_values, self.states))