"""A fake policy for tests."""
import os


class ParticipantInputPolicy:
    """A policy that returns the participant's input as its action, with the last reward and the
    session id, and records what it learns."""

    def __init__(self):
        self.reward = None
        self.transitions = []

    def predict(self, observation, participant_input=None):
        """Return the participant's input, the last reward and the session id."""
        return {
            'reward': self.reward,
            'participant_input': participant_input,
            'session': os.environ.get('SHARPIE_SESSION'),
        }

    def update(self, observation, action, reward, done, next_observation):
        """Keep the reward for the next call to predict and record the transition."""
        self.reward = reward
        self.transitions.append((observation, action, reward, done, next_observation))


policy = ParticipantInputPolicy()
