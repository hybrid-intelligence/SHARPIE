"""Tests for the runner program with SHARPIE's real queue and game room, served by Daphne."""
import asyncio
import time
from pathlib import Path
from unittest.mock import ANY
from urllib.parse import urlparse

import pytest
from channels.testing import ChannelsLiveServerTestCase
from django.urls import reverse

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
    def _prepare(self, experiment, runner, start_runner, make_participant, join_room):
        """A short, fast episode and the runner program started."""
        experiment.environment.metadata = {'max_steps': MAX_STEPS}
        experiment.environment.save()
        experiment.target_fps = 100
        experiment.save()
        self.agent = experiment.agents.get()
        self.experiment = experiment
        self.make_participant = make_participant
        self.join_room = join_room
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

    def play_episode(self, participant):
        """Play an episode as the participant and wait until the server has saved it; return the
        participant's inputs and the actions recorded in their session."""
        asyncio.run(asyncio.wait_for(participant.run(), TIMEOUT))
        session = Session.objects.get(participants__user__username=participant.participant_id)
        wait_until(lambda: Session.objects.filter(pk=session.pk, status='completed').exists())
        inputs = [sample.action_taken for sample in participant.metrics.samples]
        records = Record.objects.filter(episode__session=session).order_by('step_index')
        actions = [record.action for record in records]
        return inputs, actions

    def add_participant(self, name='participant', room='room1'):
        """Create a participant who joins the room in a session of their own; return a simulator
        that plays as them."""
        session_id = self.join_room(self.make_participant(name), self.experiment, room=room)
        url = self.live_server_ws_url + reverse('run', args=[self.experiment.link, room])
        return ParticipantSimulator(name, session_id, url, role=self.agent.role, seed=0)

    def test_policy_gets_the_participants_rewards(self):
        """A policy plays the agent and gets the participant's inputs as its rewards."""
        self.add_policy(inputs_type='reward')

        inputs, actions = self.play_episode(self.add_participant())

        self.assertEqual(actions, [{}] + [
            {'agent_0': {'reward': value, 'participant_input': None, 'session': ANY}}
            for value in inputs])

    def test_policy_gets_the_id_of_its_session(self):
        """In each session, the policy reads the id of that session."""
        self.add_policy(inputs_type='reward')
        first = self.add_participant('first', room='room1')
        second = self.add_participant('second', room='room2')

        _, first_actions = self.play_episode(first)
        _, second_actions = self.play_episode(second)

        reported = [{action['agent_0']['session'] for action in actions[1:]}
                    for actions in (first_actions, second_actions)]
        session_ids = [{str(session.id)} for session in Session.objects.order_by('id')]
        self.assertEqual(reported, session_ids)
