"""Shared pytest fixtures for SHARPIE's tests."""
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from channels.testing import WebsocketCommunicator
from django.contrib.auth.models import User
from django.test import Client, override_settings
from django.urls import reverse
from django.utils import timezone

from sharpie.benchmark import noop_environment
from sharpie.runner.manage import encode_frame
from sharpie.webserver.accounts.models import Participant
from sharpie.webserver.experiment.models import Agent, Environment, Experiment
from sharpie.webserver.runner.models import Runner
from sharpie.webserver.server.asgi import application

NOOP_ENVIRONMENT = Path(noop_environment.__file__)
EXPERIMENT_LINK = 'test'
ROOM = 'room1'


@pytest.fixture(scope='module')
def in_memory_channel_layer():
    """Use Channels' in-memory channel layer instead of Redis. It is set for the whole test file,
    so that it is in place before a Daphne test class starts its server."""
    channel_layers = {'default': {'BACKEND': 'channels.layers.InMemoryChannelLayer'}}
    with override_settings(CHANNEL_LAYERS=channel_layers):
        yield


@pytest.fixture
def jpeg_frame():
    """A small black frame, encoded the way the runner sends frames."""
    return encode_frame(np.zeros((8, 8, 3), dtype=np.uint8))


@pytest.fixture
def noop_environment():
    """Path to the benchmark's NoOp environment, which SHARPIE can run without any setup."""
    return NOOP_ENVIRONMENT


@pytest.fixture
def make_experiment(db, noop_environment):
    """Return a function that creates the test experiment with the given participant roles."""
    def make(participant_roles=('agent_0',)):
        environment = Environment.objects.create(
            name='NoOp', filepaths={'environment': str(noop_environment)})
        experiment = Experiment.objects.create(
            name='Test experiment', link=EXPERIMENT_LINK, environment=environment,
            short_description='Test', long_description='Test')
        for role in participant_roles:
            experiment.agents.add(Agent.objects.create(role=role, name=role, participant=True))
        return experiment
    return make


@pytest.fixture
def experiment(make_experiment):
    """An experiment with the NoOp environment and one participant role, agent_0."""
    return make_experiment()


@pytest.fixture
def make_participant(db):
    """Return a function that creates a participant who has given consent."""
    def make(username='participant'):
        user = User.objects.create_user(username, password='password')
        Participant.objects.create(user=user, agreed_at=timezone.now())
        return user
    return make


@pytest.fixture
def participant(make_participant):
    """A participant who has given consent."""
    return make_participant()


@pytest.fixture
def join_room():
    """Return a function that logs a participant in, joins a room through the configuration page
    and returns their session ID."""
    def join(participant, experiment, role='agent_0', room=ROOM):
        client = Client()
        client.force_login(participant)
        response = client.post(reverse('config', args=[experiment.link]),
                               {'room': room, 'role': role})
        assert response.status_code == 302
        return client.cookies['sessionid'].value
    return join


@pytest.fixture
def participant_session_id(join_room, participant, experiment):
    """The session ID of the participant after joining room1 as agent_0."""
    return join_room(participant, experiment)


@pytest.fixture
def room_path():
    """Path of room1's game page; the page opens its WebSocket on the same path."""
    return reverse('run', args=[EXPERIMENT_LINK, ROOM])


@pytest.fixture
def runner(db):
    """A runner registered with the server under a known connection key."""
    return Runner.objects.create(connection_key='runner-key')


@pytest.fixture
def start_runner():
    """Return a function that starts the runner program against a server port;
    all runner programs are stopped after the test."""
    processes = []

    def start(port, key='runner-key'):
        process = subprocess.Popen([sys.executable, '-m', 'sharpie.runner.manage', 'runserver',
                                    '--port', str(port), '--connection-key', key])
        processes.append(process)
        return process

    yield start
    for process in processes:
        process.terminate()
        process.wait()


@pytest.fixture
async def room_connection(room_path):
    """Return a function that creates a connection to room1's game room, as a participant
    (by session ID) or as a runner; all connections are closed after the test."""
    communicators = []

    def connection(session_id=None, runner=None):
        headers = []
        if session_id is not None:
            headers.append((b'cookie', f'sessionid={session_id}'.encode()))
        if runner is not None:
            headers.append((b'authorization', runner.connection_key.encode()))
        communicator = WebsocketCommunicator(application, room_path, headers=headers)
        communicators.append(communicator)
        return communicator

    yield connection
    for communicator in communicators:
        await communicator.disconnect()


@pytest.fixture(scope='session')
def django_db_modify_db_settings(django_db_modify_db_settings_parallel_suffix, request,
                                 tmp_path_factory):
    """When Daphne tests run, keep the SQLite test database in a file, so Daphne's separate
    process can open it; other runs keep the faster in-memory database."""
    if not any(item.get_closest_marker('daphne') for item in request.session.items):
        return
    from django.conf import settings
    database = settings.DATABASES['default']
    database.setdefault('TEST', {})['NAME'] = str(tmp_path_factory.mktemp('db') / 'test.sqlite3')
    # The test database is thrown away after the run, so don't wait for the disk on each write.
    database.setdefault('OPTIONS', {})['init_command'] = 'PRAGMA synchronous=OFF'


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items):
    """Run the Daphne tests first: Daphne is started by forking the test process, which is only
    safe while no other threads are running."""
    items.sort(key=lambda item: item.get_closest_marker('daphne') is None)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Stop a Daphne test from forking the test process while other threads are running."""
    if item.get_closest_marker('daphne') and threading.active_count() > 1:
        pytest.fail('Daphne tests must run before other tests')
