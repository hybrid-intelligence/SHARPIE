"""A policy for tests: each action repeats what the runner gave the policy, so that the recorded
actions show it."""


class FakePolicy:
    """Answer with the last reward and the participant's input."""

    def __init__(self):
        self.reward = None

    def predict(self, observation, participant_input=None):
        """Return, as the action, what the policy was given; the NoOp environment ignores it."""
        return {'reward': self.reward, 'participant_input': participant_input}

    def update(self, observation, action, reward, done, next_observation):
        """Remember the reward."""
        self.reward = reward


policy = FakePolicy()
