import random
from typing import List, Optional, Tupel, Tuple
from catanatron.models.player import Color
from catanatron.gym.board_tensor_features import create_board_tensor
import gymnasium
import catanatron.gym
from catanatron.players.agz_rl import AlphaGoZeroPlayer
from collections import deque
import numpy as np
import os
# os.environ["KERAS_BACKEND"] = "torch"
import keras


class AlphaGoZeroTrainer():
    def __init__(self, model_path=None):
        self.current_model = self._create_or_load_model(model_path)
        self.best_model = keras.models.clone_model(self.current_model)
        self.training_data = deque(maxlen=10000)  # replay buffer
        # Initialize training parameters here

    def _create_or_load_model(self, path=None):
        if path:
            return keras.models.load_model(path)
        else:
            return AlphaGoZeroPlayer(Color.BLUE).model

    def train(self, num_iterations=100, games_per_iteration=100, training_epochs=10, eval_games=20):
        for iteration in range(num_iterations):
            print(f"Starting iteration {iteration+1}/{num_iterations}")
            # Self-play to generate training data
            
            # 1. Self-play to generate training data.
            new_data = self._generate_self_play_data(games_per_iteration)
            self.training_data.extend(new_data)

            # 2. Train NN on collected data
            if (len(self.training_data) >= 1000):
                print(f"Training NN on {len(self.training_data)} samples")
                self._train_network(epochs=training_epochs)
            
            # 3. Evaluate new model against previous best
            if (iteration % 5 == 0):
                print("Evaluating new model against previous best")
                if self._evaluate_model(eval_games):
                    print("New model is better! Updating best model.")
                    self.best_model = keras.models.clone_model(self.model)
                    self.best_model.set_weights(self.current_model.get_weights())
                
                # Save model
                self.current_model.save(f"agz_model_iter_{iteration}.h5")

    def _generate_self_play_data(self, num_games):
        """ Generate training data throguh self-play."""
        training_examples = []

        for game_num in range(num_games):
          training_examples.extend(self._play_self_game())
          if (game_num + 1) % 20 == 0:
              print(f"Completed {game_num + 1}/{num_games} self-play games")

        return training_examples

    
    def _play_self_game(self):
        _, training_examples = self._play_game(self.current_model, self.current_model, collect_training_data=True)
        return training_examples
    
    def _play_evaluation_game(self):
        p0_won, _ = self._play_game(self.current_model, self.best_model, collect_training_data=False)
        return p0_won
    
    def _play_game(self, p0_model, p1_model, collect_training_data=True) -> Tuple[bool, Optional[List[Tuple[np.ndarray, np.ndarray, int]]]]:
        """
        Shared method to play a game between two models.
        
        Args:
            p0_model: Model for player 0 (BLUE)
            p1_model: Model for player 1 (RED) 
            collect_training_data: Whether to collect training data or just return winner
            
        Returns:
            If collect_training_data=True: Tuple[True if p0 won, list of training examples]
            If collect_training_data=False: Tuple[True if p0 won, None]]
        """
        p0 = AlphaGoZeroPlayer(color=Color.BLUE, model=p0_model)
        p1 = AlphaGoZeroPlayer(color=Color.RED, model=p1_model)
        
        env = gymnasium.make("catanatron/Catanatron-v0", config={
            "representation": "mixed",
            "enemies": [p1]
        })

        game_history = [] if collect_training_data else None
        env.reset()
        
        while True:
            current_player = p0 if env.game.state.current_player_index == 0 else p1
            
            # Get action and probabilities
            action, action_probs = current_player.decide_with_probs(
                env.game, env.game.state.playable_actions
            )

            # Collect training data if needed
            if collect_training_data:
                state_tensor = create_board_tensor(env.game, current_player.color)
                game_history.append({
                    "state": state_tensor.copy(),
                    "action_probs": action_probs,
                    "player_color": current_player.color
                    # Value to be filled in at game end.
                })

            observation, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                winning_color = env.game.winning_color()
                p0_won = winning_color == Color.BLUE
                env.close()
                
                if collect_training_data:
                    # Return training examples
                    training_examples = []
                    for example in game_history:
                        if example['player_color'] == winning_color:
                            value = 1
                        elif winning_color is None:
                            value = 0
                        else:
                            value = -1

                        training_examples.append((
                            example['state'], 
                            example['action_probs'], 
                            value
                        ))
                    return p0_won, training_examples
                else:
                    return p0_won, None

    def _train_network(self, epochs):
      if len(self.training_data) < 32:  # Min batch size.
          return
      
      # Sample training batch.
      batch = random.sample(list(self.training_data), min(512, len(self.training_data)))  # Max batch size.

      # Prepare training data.
      states = np.array([example[0] for example in batch])
      action_probs = np.array([example[1] for example in batch])
      values = np.array([example[2] for example in batch])

      # Train the model.
      history = self.current_model.fit(
          states, 
          {"policy_head": action_probs, "value_head": values}, 
          batch_size=32, 
          epochs=epochs, 
          verbose=1,
          validation_split=0.1
      )
      print(f'Training loss: {history.history["loss"][-1]:.4f}')

    def _evaluate_model(self, num_games):
      """Evaluate the current model against the best model."""
      wins = 0
      for _ in range(num_games):
          if self._play_evaluation_game():
              wins += 1
      win_rate = wins / num_games
      print(f"Evaluation win rate: {win_rate:.2%}")
      return win_rate > 0.55  # Accept new model if win rate >
    

if __name__ == "__main__":
    trainer = AlphaGoZeroTrainer()
    trainer.train(num_iterations=50, games_per_iteration=50, training_epochs=5, eval_games=20)


# env = gymnasium.make("catanatron/Catanatron-v0", config={
#     "representation": "mixed",
#     "enemies": [AlphaGoZeroPlayer(Color.RED)]})
# p0 = AlphaGoZeroPlayer(Color.BLUE)

# observation, info = env.reset()
# for _ in range(100):
#     # your agent here (this takes random actions)
#     action = p0.decide(env.game, env.game.state.playable_actions)

#     observation, reward, terminated, truncated, info = env.step(action)
#     print(f'Player {env.game.state.current_player_index} took action {action} and got reward {reward}')

#     done = terminated or truncated
#     if done:
#         observation, info = env.reset()
# env.close()