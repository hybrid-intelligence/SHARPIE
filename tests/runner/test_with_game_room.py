"""Tests for the runner program with SHARPIE's real queue and game room, served by Daphne."""
import asyncio
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest
from channels.testing import ChannelsLiveServerTestCase

from sharpie.benchmark.participant_simulator import ParticipantSimulator
from sharpie.webserver.data.models import Record, Session
from sharpie.webserver.experiment.models import Policy
from sharpie.webserver.runner.models import Runner

PARTICIPANT_INPUT_POLICY = Path(__file__).parents[1] / 'util' / 'participant_input_policy.py'
MAX_STEPS = 3
TIMEOUT = 30


def wait_until(condition):
    """Wait until the server has saved a change that makes the condition true."""
    deadline = time.monotonic() + TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, 'The server did not save the change in time'
        time.sleep(0.05)


@pytest.mark.daphne
@pytest.mark.usefixtures('in_memory_channel_layer')
class RunnerWithGameRoomTests(ChannelsLiveServerTestCase):
    """The runner program playing games from SHARPIE's real web server."""

    @pytest.fixture(autouse=True)
    def _prepare(self, experiment, participant_session_id, runner, room_path, start_runner):
        """A short, fast episode, a simulated participant, and the runner program started."""
        experiment.environment.metadata = {'max_steps': MAX_STEPS}
        experiment.environment.save()
        experiment.target_fps = 100
        experiment.save()
        self.agent = experiment.agents.get()
        self.participant = ParticipantSimulator(
            'participant', participant_session_id, self.live_server_ws_url + room_path,
            role=self.agent.role, seed=0)
        self.runner_program = start_runner(
            urlparse(self.live_server_url).port, runner.connection_key)

    def tearDown(self):
        """Stop the runner before Django empties the database: the server saves the runner once
        more when it leaves, which would put it back for the next test."""
        self.runner_program.terminate()
        wait_until(Runner.objects.filter(status='disconnected').exists)

    def add_policy(self, inputs_type):
        """Let the fake policy play the agent, with the participant's inputs used as inputs_type."""
        self.agent.policy = Policy.objects.create(
            name='Participant input', filepaths={'policy': str(PARTICIPANT_INPUT_POLICY)},
            checkpoint_interval=1)
        self.agent.inputs_type = inputs_type
        self.agent.save()

    def play_episode(self):
        """Play the episode as the participant and wait until the server has saved it; return the
        participant's inputs and the recorded actions."""
        asyncio.run(asyncio.wait_for(self.participant.run(), TIMEOUT))
        wait_until(Session.objects.filter(status='completed').exists)
        inputs = [sample.action_taken for sample in self.participant.metrics.samples]
        actions = [record.action for record in Record.objects.order_by('step_index')]
        return inputs, actions

    def test_policy_gets_the_participants_rewards(self):
        """A policy plays the agent and gets the participant's inputs as its rewards."""
        self.add_policy(inputs_type='reward')

        inputs, actions = self.play_episode()

        self.assertEqual(actions, [{}] + [
            {'agent_0': {'reward': value, 'participant_input': None}} for value in inputs])
