// @vitest-environment jsdom
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const pageMarkup = () => `
  <img id="image" style="display: none">
  <div id="loading_div" style="display: block"></div>
  <ul id="details"></ul>
  <div id="waiting_for_input_keyboard" style="display: none"></div>
  <div id="waiting_for_input_text" style="display: none"></div>
  <div class="keyboard-key" data-key="w"></div>
  <div class="keyboard-key" data-key="a"></div>
  <span class="key-feedback" data-feedback="w"></span>
  <span class="key-feedback" data-feedback="a"></span>
`;

class MockWebSocket {
  static latest;

  constructor(url) {
    this.url = url;
    this.sent = [];
    this.closed = false;
    this.onopen = null;
    this.onmessage = null;
    this.onerror = null;
    this.onclose = null;
    MockWebSocket.latest = this;
  }

  send(data) {
    this.sent.push(data);
  }

  close() {
    this.closed = true;
    this.onclose?.({});
  }

  // Simulate a message arriving from the server without a real connection.
  receive(data) {
    this.onmessage?.({ data: JSON.stringify(data) });
  }
}

let socket;

function press(key) {
  const event = new KeyboardEvent('keydown', {
    key,
    bubbles: true,
    cancelable: true,
  });
  document.dispatchEvent(event);
  return event;
}

function release(key) {
  const event = new KeyboardEvent('keyup', {
    key,
    bubbles: true,
    cancelable: true,
  });
  document.dispatchEvent(event);
  return event;
}

function serverFrame(overrides = {}) {
  return {
    image: 'ZmFrZS1pbWFnZQ==', // harmless mock base64 payload
    step: 1,
    ...overrides,
  };
}

beforeAll(async () => {
  document.body.innerHTML = pageMarkup();

  // These globals are configuration/state expected by the current scripts.
  Object.assign(globalThis, {
    ws_setting: 'ws',
    inputsListened: ['w', 'a'],
    inputsForwarded: [],
    inputsMapping: {
      w: 'move_up',
      a: 'move_left',
      default: 'no_action',
    },
    multipleInputs: true,
    waitForInputs: false,
    textualInputs: false,
    keyDisplayMap: {
      w: { label: 'Move up' },
      a: { label: 'Move left' },
    },
    // websocket.js calls this global helper after sending keyboard actions.
    clearAllVisualFeedback: () => {
      document
        .querySelectorAll('.keyboard-key.pressed')
        .forEach((element) => element.classList.remove('pressed'));
    },
  });

  // Stub before importing websocket.js because it constructs WebSocket at import time.
  vi.stubGlobal('WebSocket', MockWebSocket);

  // Import once so the document event listeners are registered once.
  await import('../../../../../../sharpie/webserver/experiment/static/experiment/js/inputListener.js');
  await import('../../../../../../sharpie/webserver/experiment/static/experiment/js/websocket.js');

  socket = MockWebSocket.latest;
});

beforeEach(() => {
  document.body.innerHTML = pageMarkup();
  globalThis.inputsForwarded = [];
  globalThis.multipleInputs = true;
  globalThis.waitForInputs = false;
  globalThis.textualInputs = false;

  socket.sent.length = 0;
  socket.closed = false;

  // Reset websocket.js's private submitted-instruction state between tests.
  document.dispatchEvent(
    new CustomEvent('instruction-submit', {
      detail: { instruction: null },
    }),
  );
});

afterAll(() => {
  vi.unstubAllGlobals();
});

describe('inputListener.js', () => {
  it('captures listened keys, avoids duplicate presses, and shows configured feedback', () => {
    const event = press('w');
    press('w'); // repeated keydown must not add a duplicate

    expect(event.defaultPrevented).toBe(true);
    expect(globalThis.inputsForwarded).toEqual(['w']);
    expect(document.querySelector('.keyboard-key[data-key="w"]')
      .classList.contains('pressed')).toBe(true);

    const feedback = document.querySelector('.key-feedback[data-feedback="w"]');
    expect(feedback.textContent).toBe('Move up');
    expect(feedback.classList.contains('show')).toBe(true);
    expect(feedback.classList.contains('action')).toBe(true);
  });

  it('keeps distinct simultaneous key presses in the forwarded list', () => {
    press('w');
    press('a');

    expect(globalThis.inputsForwarded).toEqual(['w', 'a']);
  });

  it('hides the pressed-key visual on keyup but retains the pending input until it is sent', () => {
    press('w');
    release('w');

    // Current implementation removes the visual class on keyup, but leaves the
    // pending command in inputsForwarded. websocket.js clears it after sending.
    expect(document.querySelector('.keyboard-key[data-key="w"]')
      .classList.contains('pressed')).toBe(false);
    expect(globalThis.inputsForwarded).toEqual(['w']);
  });
});

describe('websocket.js and client input-to-send flow', () => {
  it('displays a received frame, sends the mapped keyboard action, then clears the input', () => {
    press('w');
    socket.receive(serverFrame());

    expect(document.getElementById('image').src)
      .toBe('data:image/jpeg;base64,ZmFrZS1pbWFnZQ==');
    expect(document.getElementById('image').style.display).toBe('block');
    expect(document.getElementById('details').innerHTML).toContain('Step 1');

    expect(socket.sent).toHaveLength(1);
    expect(JSON.parse(socket.sent[0])).toEqual({
      type: 'private',
      action: ['move_up'],
    });
    expect(globalThis.inputsForwarded).toEqual([]);
    expect(document.querySelector('.keyboard-key.pressed')).toBeNull();
  });

  it('sends a submitted text instruction when the next frame arrives', () => {
    globalThis.textualInputs = true;
    document.dispatchEvent(
      new CustomEvent('instruction-submit', {
        detail: { instruction: 'move to the left' },
      }),
    );

    socket.receive(serverFrame({ step: 2 }));

    expect(socket.sent).toHaveLength(1);
    expect(JSON.parse(socket.sent[0])).toEqual({
      type: 'private',
      action: 'move to the left',
    });
  });

  it('closes the socket and shows an error when the server reports one', () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    const logSpy = vi.spyOn(console, "log").mockImplementation(() => {});

    socket.receive({ error: 'Test error' });

    expect(socket.closed).toBe(true);
    expect(document.getElementById('image').style.display).toBe('none');
    expect(document.getElementById('loading_div').style.display).toBe('block');
    expect(document.getElementById('loading_div').innerHTML).toContain('Test error');

    expect(consoleError).not.toHaveBeenCalled();
    expect(logSpy).toHaveBeenCalled();
    consoleError.mockRestore();

  });
});
