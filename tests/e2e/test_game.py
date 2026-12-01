"""End-to-end tests: a whole game with the real server, Redis, runner and simulated participant."""
import asyncio
import copy
import subprocess
import sys
from urllib.parse import urlparse

import pytest
from asgiref.sync import sync_to_async
from channels.testing import ChannelsLiveServerTestCase
from django.conf import settings
from django.test import override_settings

from sharpie.benchmark.participant_simulator import ParticipantSimulator
from sharpie.webserver.data.models import Record, Session

pytestmark = [pytest.mark.daphne, pytest.mark.redis]

MAX_STEPS = 3


@pytest.fixture(scope='module', autouse=True)
def sharpie_channel_layer_on_test_redis(redis_proc):
    """Point SHARPIE's own channel layer settings at the test's Redis, before Daphne starts."""
    channel_layers = copy.deepcopy(settings.CHANNEL_LAYERS)
    channel_layers['default']['CONFIG']['hosts'] = [(redis_proc.host, redis_proc.port)]
    with override_settings(CHANNEL_LAYERS=channel_layers):
        yield


class OneParticipantPlaysAnEpisodeTests(ChannelsLiveServerTestCase):
    """One simulated participant plays a whole NoOp episode with the real runner."""

    @pytest.fixture(autouse=True)
    def _prepare(self, experiment, participant_session_id, runner, room_path):
        """A short, fast episode, a participant who joined room1, and the runner program started."""
        experiment.environment.metadata = {'max_steps': MAX_STEPS}
        experiment.environment.save()
        experiment.target_fps = 100
        experiment.save()
        self.session_id = participant_session_id
        self.runner = runner
        self.room_path = room_path
        runner_program = subprocess.Popen(
            [sys.executable, '-m', 'sharpie.runner.manage', 'runserver', '--hostname', 'localhost',
             '--port', str(urlparse(self.live_server_url).port),
             '--connection-key', runner.connection_key])
        yield
        runner_program.terminate()
        runner_program.wait()

    async def test_one_participant_plays_an_episode(self):
        """The episode runs to the end, its steps are recorded, and the runner is free again."""
        simulator = ParticipantSimulator(participant_id='1', session_cookie=self.session_id,
                                         ws_url=self.live_server_ws_url + self.room_path,
                                         role='agent_0', num_steps=MAX_STEPS, seed=0)

        metrics = await asyncio.wait_for(simulator.run(), timeout=60)

        self.assertTrue(metrics.connected)
        self.assertEqual(metrics.errors, [])
        session = await sync_to_async(Session.objects.get)()
        for _ in range(100):
            await sync_to_async(session.refresh_from_db)()
            if session.status == 'completed':
                break
            await asyncio.sleep(0.1)
        self.assertEqual(session.status, 'completed')
        self.assertEqual(await sync_to_async(Record.objects.count)(), MAX_STEPS + 1)
        await sync_to_async(self.runner.refresh_from_db)()
        self.assertEqual(self.runner.status, 'idle')
