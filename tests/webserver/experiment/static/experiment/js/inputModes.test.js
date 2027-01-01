import {
  afterAll,
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";

const untestedModes = [
  { multipleInputs: false, waitForInputs: false },
  { multipleInputs: false, waitForInputs: true },
  { multipleInputs: true, waitForInputs: true },
];

const textualModeCases = [
  { multipleInputs: false, waitForInputs: false },
  { multipleInputs: false, waitForInputs: true },
  { multipleInputs: true, waitForInputs: false },
  { multipleInputs: true, waitForInputs: true },
];

function submitInstruction(instruction) {
  document.dispatchEvent(
    new CustomEvent("instruction-submit", {
      detail: { instruction },
    })
  );
}

class MockWebSocket {
  static instance;

  constructor(url) {
    this.url = url;
    this.send = vi.fn();
    this.close = vi.fn();
    MockWebSocket.instance = this;
  }
}

let websocket;

beforeAll(async () => {
  vi.stubGlobal("WebSocket", MockWebSocket);
  vi.stubGlobal("ws_setting", "ws");
  vi.stubGlobal("clearAllVisualFeedback", vi.fn());

  // Import once so the document event listeners are registered once.
  await import(
    "../../../../../../sharpie/webserver/experiment/static/experiment/js/inputListener.js"
  );

  ({ websocket } = await import(
    "../../../../../../sharpie/webserver/experiment/static/experiment/js/websocket.js"
  ));
});

beforeEach(() => {
  vi.useFakeTimers();

  document.body.innerHTML = `
    <img id="image">
    <div id="loading_div"></div>
    <ul id="details"></ul>
    <div id="waiting_for_input_keyboard"></div>
    <div id="waiting_for_input_text"></div>
  `;

  Object.assign(globalThis, {
    inputsListened: ["a", "b"],
    inputsForwarded: [],
    inputsMapping: {
      default: "DEFAULT",
      a: "ACTION_A",
      b: "ACTION_B",
    },
    textualInputs: false,
  });

  MockWebSocket.instance.send.mockClear();
  MockWebSocket.instance.close.mockClear();
});

afterEach(() => {
  vi.useRealTimers();
});

afterAll(() => {
  vi.unstubAllGlobals();
});

function pressKey(key) {
  document.dispatchEvent(
    new KeyboardEvent("keydown", {
      key,
      bubbles: true,
      cancelable: true,
    })
  );
}

function sendFrame() {
  websocket.onmessage({
    data: JSON.stringify({
      image: "test-image-data",
      step: 1,
    }),
  });
}

describe.each(untestedModes)(
  "multipleInputs=$multipleInputs, waitForInputs=$waitForInputs",
  ({ multipleInputs, waitForInputs }) => {
    beforeEach(() => {
      globalThis.multipleInputs = multipleInputs;
      globalThis.waitForInputs = waitForInputs;
    });

    it("forwards keys and sends the corresponding action", async () => {
      if (waitForInputs) {
        // The server frame starts the wait-for-input interval.
        sendFrame();
        expect(MockWebSocket.instance.send).not.toHaveBeenCalled();
      }

      pressKey("a");
      pressKey("b");

      // Single-input mode accepts only the first key; multiple-input mode
      // accepts both.
      expect(globalThis.inputsForwarded).toEqual(
        multipleInputs ? ["a", "b"] : ["a"]
      );

      if (!waitForInputs) {
        // Without waiting, the frame sends the current input immediately.
        sendFrame();
      } else {
        // With waiting enabled, the action is sent on the interval check.
        await vi.advanceTimersByTimeAsync(100);
      }

      const sentMessage = JSON.parse(
        MockWebSocket.instance.send.mock.calls[0][0]
      );

      expect(sentMessage).toEqual({
        type: "private",
        action: multipleInputs
          ? ["ACTION_A", "ACTION_B"]
          : "ACTION_A",
      });
    });
  }
);

describe.each(textualModeCases)(
  "textualInputs=true, multipleInputs=$multipleInputs, waitForInputs=$waitForInputs",
  ({ multipleInputs, waitForInputs }) => {
    beforeEach(() => {
      globalThis.multipleInputs = multipleInputs;
      globalThis.waitForInputs = waitForInputs;
      globalThis.textualInputs = true;
    });

    it.each(["keyboard-first", "text-first"])(
      "sends the text instruction when input order is %s",
      async (inputOrder) => {
        if (waitForInputs) {
          // Start waiting for an input.
          sendFrame();
          expect(MockWebSocket.instance.send).not.toHaveBeenCalled();
        }

        const pressKeys = () => {
          pressKey("a");

          // In multiple-input mode, this second key is also accepted.
          if (multipleInputs) {
            pressKey("b");
          }
        };

        if (inputOrder === "keyboard-first") {
          pressKeys();
          submitInstruction("a");
        } else {
          submitInstruction("a");
          pressKeys();
        }

        // Confirm the keyboard listener received the key(s).
        expect(globalThis.inputsForwarded).toEqual(
          multipleInputs ? ["a", "b"] : ["a"]
        );

        if (waitForInputs) {
          await vi.advanceTimersByTimeAsync(100);
        } else {
          sendFrame();
        }

        expect(MockWebSocket.instance.send).toHaveBeenCalledTimes(1);

        const sentMessage = JSON.parse(
          MockWebSocket.instance.send.mock.calls[0][0]
        );

        // Text "a" wins; keyboard "a" would map to "ACTION_A".
        expect(sentMessage).toEqual({
          type: "private",
          action: "a",
        });
      }
    );
  }
);

describe("text input keyboard handling", () => {
  beforeEach(() => {
    globalThis.textualInputs = true;
    globalThis.multipleInputs = false;
    globalThis.waitForInputs = false;
    globalThis.inputsForwarded = [];
  });

  it("does not consume a key that should be typed into the text box", () => {
    const textBox = document.createElement("input");
    textBox.type = "text";
    document.body.appendChild(textBox);

    const event = new KeyboardEvent("keydown", {
      key: "a",
      bubbles: true,
      cancelable: true,
    });

    textBox.dispatchEvent(event);

    // Currently fails: inputListener.js prevents the default key action
    // and adds "a" to inputsForwarded.
    expect(event.defaultPrevented).toBe(false);
    expect(globalThis.inputsForwarded).not.toContain("a");
  });
});

describe("single-input key lockout", () => {
  beforeEach(() => {
    globalThis.multipleInputs = false;
    globalThis.waitForInputs = false;
    globalThis.textualInputs = false;
    globalThis.inputsForwarded = [];

    MockWebSocket.instance.send.mockClear();
  });

  it("ignores a second key until the WebSocket sends and clears the first", () => {
    pressKey("a");
    expect(globalThis.inputsForwarded).toEqual(["a"]);

    // The first key is still pending, so the second key is ignored.
    pressKey("b");
    expect(globalThis.inputsForwarded).toEqual(["a"]);

    // Sending the frame uses "a" and clears the pending input.
    sendFrame();

    const sentMessage = JSON.parse(
      MockWebSocket.instance.send.mock.calls[0][0]
    );
    expect(sentMessage.action).toBe("ACTION_A");
    expect(globalThis.inputsForwarded).toEqual([]);

    // After the clear, a new key can be accepted.
    pressKey("b");
    expect(globalThis.inputsForwarded).toEqual(["b"]);
  });
});