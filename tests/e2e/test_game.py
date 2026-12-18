"""End-to-end tests: a whole game with the real server, Redis, runner and Chromium."""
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
from playwright.async_api import async_playwright, expect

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
    """One participant plays a whole NoOp episode in Chromium with the real runner."""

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
        """The page shows every step and the end of the experiment, the steps are recorded,
        and the runner is free again."""
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            page = await browser.new_page()
            await page.context.add_cookies([{'name': 'sessionid', 'value': self.session_id,
                                             'url': self.live_server_url}])
            await page.goto(self.live_server_url + self.room_path)

            completed = page.get_by_text('This experiment is completed')
            await expect(completed).to_be_visible(timeout=60_000)
            await page.get_by_role('button', name='Details').click()
            await expect(page.get_by_text(f'Step {MAX_STEPS + 1}')).to_be_visible()
            await browser.close()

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
