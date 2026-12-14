"""Unit tests for the runner's logic, with the connection to the server mocked where needed."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from websockets.sync.client import ClientConnection

from sharpie.runner import manage
from sharpie.runner.manage import receive_message

UTIL = Path(__file__).parents[1] / 'util'


def test_receive_message_returns_the_batched_participant_actions():
    """The runner returns the actions the server batched for participant agents."""
    websocket = Mock(spec=ClientConnection)
    websocket.recv.return_value = json.dumps({'batch_actions': {'agent_0': 2}})
    agents_settings = {'agent_0': {'participant': True}}

    assert receive_message(websocket, agents_settings) == {'agent_0': 2}


def test_receive_message_does_not_wait_without_participant_agents():
    """Without participant agents, the runner doesn't wait for a message."""
    websocket = Mock(spec=ClientConnection)
    agents_settings = {'agent_0': {'participant': False}}

    assert receive_message(websocket, agents_settings) == {}
    websocket.recv.assert_not_called()


@pytest.fixture
def play_episode(monkeypatch):
    """Return a function that plays an episode and returns its environment and policy."""

    def play(checkpoint_interval):
        environment_settings = {
            'files': {'environment': {'path': str(UTIL / 'recording_environment.py')}}}
        agents_settings = {'agent_0': {
            'participant': False,
            'inputs_type': 'actions',
            'policy': {
                'files': {'policy': {'path': str(UTIL / 'participant_input_policy.py')}},
                'checkpoint_interval': checkpoint_interval}}}

        # run_episode loads its own environment and policies and doesn't return them. Load them
        # here and make it use these, so that the test can read what they recorded.
        environment = manage.load_environment(environment_settings)
        policies, intervals = manage.load_policies(agents_settings)
        monkeypatch.setattr(manage, 'load_environment', lambda settings: environment)
        monkeypatch.setattr(manage, 'load_policies', lambda settings: (policies, intervals))

        manage.run_episode(
            Mock(spec=ClientConnection), environment_settings, agents_settings,
            {'target_fps': 1000, 'wait_for_inputs': False})
        assert environment.transitions, 'The runner did not play the episode'
        return environment, policies['agent_0']

    return play


def test_policy_learns_from_every_step(play_episode):
    """A policy that learns at every step gets what really happened in each step."""
    environment, policy = play_episode(checkpoint_interval=1)

    # The runner also calls update once before the first step, so only the last calls count
    steps = len(environment.transitions)
    assert policy.transitions[-steps:] == environment.transitions


def test_policy_learns_at_the_end_of_the_episode(play_episode):
    """A policy that learns at the end of the episode gets what happened in the last step."""
    environment, policy = play_episode(checkpoint_interval=-2)

    assert policy.transitions == environment.transitions[-1:]
