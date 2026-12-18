"""A fake environment for tests."""
import numpy as np

MAX_STEPS = 3


class RecordingEnvironment:
    """A short game for one agent that records what happens in each step."""

    def __init__(self):
        self.state = 'state 0'
        self.transitions = []

    def reset(self):
        """Return the first state."""
        return self.state, {}

    def step(self, actions):
        """Go to the next state, with a different reward for each step."""
        step = len(self.transitions) + 1
        old_state, self.state = self.state, f'state {step}'
        reward = step * 10
        done = step == MAX_STEPS
        self.transitions.append((old_state, actions['agent_0'], reward, done, self.state))
        return self.state, reward, done, False, {}

    def render(self):
        """Return a black picture."""
        return np.zeros((8, 8, 3))


environment = RecordingEnvironment
