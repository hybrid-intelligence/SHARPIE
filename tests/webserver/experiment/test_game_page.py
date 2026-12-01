"""Browser tests for the game page, with the game room faked in the browser."""
import asyncio
import json

import pytest
from playwright.async_api import expect


@pytest.fixture
def left_arrow_moves_left(experiment):
    """Map the left arrow key to action 1 for the participant's agent."""
    experiment.agents.update(keyboard_inputs={'ArrowLeft': 1, 'default': 0})


async def open_game_page(page, live_server, session_id, room_path):
    """Open the game page as the participant, with the game room faked; return the fake room."""
    room = asyncio.get_running_loop().create_future()
    await page.route_web_socket(f'**{room_path}', lambda websocket: room.set_result(websocket))
    await page.context.add_cookies([{'name': 'sessionid', 'value': session_id,
                                     'url': live_server.url}])
    await page.goto(live_server.url + room_path)
    return await room


async def test_frame_from_the_game_room_is_shown(live_server, participant_session_id, room_path,
                                                 jpeg_frame, page):
    """A frame arriving from the game room is shown on the page, with its step."""
    room = await open_game_page(page, live_server, participant_session_id, room_path)

    room.send(json.dumps({'image': jpeg_frame, 'step': 1, 'terminated': False, 'truncated': False}))

    await expect(page.locator('#image')).to_be_visible()
    await expect(page.locator('#image')).to_have_attribute(
        'src', f'data:image/jpeg;base64,{jpeg_frame}')
    await expect(page.locator('#details')).to_contain_text('Step 1')


async def test_pressed_key_is_sent_as_the_action(live_server, left_arrow_moves_left,
                                                 participant_session_id, room_path, jpeg_frame,
                                                 page):
    """With a key held down, the page answers the next frame with that key's action."""
    room = await open_game_page(page, live_server, participant_session_id, room_path)
    sent = asyncio.get_running_loop().create_future()
    room.on_message(lambda message: sent.done() or sent.set_result(json.loads(message)))

    await page.keyboard.down('ArrowLeft')
    room.send(json.dumps({'image': jpeg_frame, 'step': 1, 'terminated': False, 'truncated': False}))

    assert await asyncio.wait_for(sent, timeout=5) == {'type': 'private', 'action': 1}
