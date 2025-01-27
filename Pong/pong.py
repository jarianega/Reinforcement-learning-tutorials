# # Kilde: https://medium.com/gradientcrescent/fundamentals-of-reinforcement-learning-automating-pong-in-using-a-policy-model-an-implementation-b71f64c158ff

# import numpy as np
# import gym
# import matplotlib.pyplot as plt
# import matplotlib
# matplotlib.use('svg')
# import tensorflow as tf

# env = gym.make("Pong-v0")
# observation = env.reset()
# prev_input = None

# UP_ACTION = 2
# DOWN_ACTION = 3

# gamma = 0.99

# x_train, y_train, rewards = [], [], []
# reward_sum = 0
# episode_nb = 0

# for i in range(22):
#     if i > 20:
#         plt.imshow(observation)
#         plt.show()
#         plt.savefig(fname=f"Pong/frames/foo{i}.svg")

#     observation, _, _, _ = env.step(1)

# def prepro(I):
#     I = I[35:195]
#     I = I[::2,::2,0]
#     I[I == 144] = 0
#     I[I == 109] = 0
#     I[I !=0] = 1
#     return I.astype(np.float64).ravel()

# obs_preprocessed = prepro(observation).reshape(80,80)
# plt.imshow(obs_preprocessed, cmap='gray')
# plt.show()
# plt.savefig(fname=f"Pong/frames/prepro.svg")

# def discount_rewards(r, gamma):
#     r = np.array(r)
#     discounted_r = np.zeros_like(r)
#     running_add = 0

#     for t in reversed(range(0, r.size)):
#         if r[t] != 0:
#             running_add = 0
#         running_add = running_add * gamma + r[t]
#         discounted_r[t] = running_add

#     discounted_r -= np.mean(discounted_r)
#     discounted_r /= np.std(discounted_r)
#     return discounted_r

# import keras
# from keras.layers import Dense
# from keras.layers import Reshape
# from keras.layers import Conv2D
# from keras.layers import Flatten
# from keras.models import Sequential
# from keras.optimizers import Adam

# model = Sequential()
# model.add(Dense(units=200,input_dim=80*80,activation='relu',kernel_initializer='glorot_uniform'))
# model.add(Dense(units=1, activation='sigmoid', kernel_initializer='RandomNormal')) # output layer
# model.compile(loss='binary_crossentropy', optimizer="adam", metrics=['accuracy'])
# print(model.summary())

# history = []
# observation = env.reset()
# prev_input = None

# while True:
#     cur_input = prepro(observation)
#     #print(len(cur_input))
#     x = cur_input - prev_input if prev_input is not None else np.zeros(80*80)
#     prev_input = cur_input

#     proba = model.predict(np.expand_dims(x, axis=1).T)

#     action = UP_ACTION if np.random.uniform() < proba else DOWN_ACTION
#     y = 1 if action == 2 else 0

#     x_train.append(x)
#     y_train.append(y)

#     observation, reward, done, info = env.step(action)

#     rewards.append(reward)
#     reward_sum += reward

#     if done:
#         history.append(reward_sum)
#         print("At the end of episode", episode_nb, "the total reward was: ", reward_sum)
#         if episode_nb >= 3000 and reward_sum >= -12:
#             break
#         else:
#             episode_nb += 1
#             model.fit(x=np.vstack(x_train), y=np.vstack(y_train), verbose=1, sample_weight=discount_rewards(rewards, gamma))
#             x_train, y_train, rewards = [], [], []
#             observation = env.reset()
#             reward_sum = 0
#             prev_input = None

# plt.plot(history)
# plt.show()
# plt.savefig(fname=f"Pong/frames/history.svg")

# from gym import logger as gymlogger
# from gym.wrappers import Monitor
# gymlogger.set_level(40) # error only
# import random
# import math
# import glob
# import io
# import base64
# from IPython.display import HTML
# from IPython import display as ipythondisplay
# from pyvirtualdisplay.display import Display

# display = Display(visible=False, size=(1400, 900))
# display.start()

# def show_video():
#     mp4list = glob.glob('video/*.mp4')
#     if len(mp4list) > 0:
#         mp4 = mp4list[0]
#         video = io.open(mp4, 'r+b').read()
#         encoded = base64.b64encode(video)
#         ipythondisplay.display(HTML(data='''<video alt="test autoplay loop controls style="height: 400px;">
#                                     <source src="data:video/mp4;base64;{0}" type0"video/mp4 />
#                                     <video>'''.format(encoded.decode('ascii'))))
#     else:
#         print("Could not find video")

# def wrap_env(env):
#     enc = Monitor(env, './video', force=True)
#     return env

# env = wrap_env(gym.make('Pong-v0'))
# observation = env.reset()
# new_observation = observation
# prev_input = None
# done = False
# while True:
#     if True:
#         cur_input = prepro(observation)
#         x = cur_input - prev_input if prev_input is not None else np.zeros(80*80)
#         prev_input = cur_input
#         proba = model.predict(np.expand_dims(x, axis=1).T)
#         action = UP_ACTION if np.random.uniform() < proba else DOWN_ACTION
#         env.render()
#         observation = new_observation
#         new_observation, reward, done, info = env.step(action)
#         if done:
#             break
# env.close()
# show_video()