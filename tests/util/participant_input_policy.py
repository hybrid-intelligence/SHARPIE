"""A fake policy for tests."""


class ParticipantInputPolicy:
    """A policy that returns the participant's input as its action."""

    def __init__(self):
        self.reward = None
        self.transitions = []

    def predict(self, observation, participant_input=None):
        """Return the last reward and the participant's input."""
        return {'reward': self.reward, 'participant_input': participant_input}

    def update(self, observation, action, reward, done, next_observation):
        """Keep the reward for the next call to predict and record the transition."""
        self.reward = reward
        self.transitions.append((observation, action, reward, done, next_observation))


policy = ParticipantInputPolicy()
