from catanatron.game import Game
from catanatron.models.player import Player

from catanatron.players.tree_search_utils import list_prunned_actions
import keras
from keras import layers
import torch
from catanatron.players.tree_search_utils import execute_spectrum, list_prunned_actions
from catanatron.players.mcts import StateNode

class AlphaGoZeroPlayer(Player):
    """
    Combined policy and value network for Catan, inspired by AlphaGo Zero.
    Uses a neural network to evaluate board states and suggest moves.
    
    
    Steps to implement:
    1. Represent the board as a tensor.
    2. Build NN with residual blocks.
    3. Two heads: probability dist over legal actions, scalar probability of winning.
    """

    def __init__(self, color, model=None):
        super().__init__(color)
        self.model = model or self._build_model()
        # create NN
    
    def build_model(self, input_shape, num_actions):
        inputs = keras.Input(shape=input_shape)
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(inputs)
        for _ in range(5):
            x = self._residual_block(x)

        policy = layers.Conv2D(2, (1, 1), activation='relu')(x)
        policy = layers.Flatten()(policy)
        policy = layers.Dense(num_actions, name='policy_head')(policy)

        value = layers.Conv2D(1, (1, 1), activation='relu')(x)
        value = layers.Flatten()(value)
        value = layers.Dense(256, activation='relu')(value)
        value = layers.Dense(1, activation='tanh', name='value_head')(value)

        model = keras.Model(inputs=inputs, outputs=[policy, value])
        return model

    def _redidual_block(self, x):
        shortcut = x
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
        x = layers.Conv2D(64, (3, 3), padding='same')(x)
        x = layers.Add()([shortcut, x])
        x = layers.Activation('relu')(x)
        return x

    def decide(self, game: Game, playable_actions):
      actions = list_prunned_actions(game) if self.prunning else playable_actions
      if len(actions) == 1:
          return actions[0]
      
      root = StateNode(self.color, game.copy(), None, True)
      for _ in range(self.num_simulations):
          root.run_simulation()

      # Run simulation the same way as MCTS, but instead of choosing a random
      # action from the "best action", use the NN prior.
      # Instead of playouts, use the value function.


    def decide_with_probs(self, game: Game, playable_actions):
        pass
     
    # def decide(self, game: Game, playable_actions):
    #     pass