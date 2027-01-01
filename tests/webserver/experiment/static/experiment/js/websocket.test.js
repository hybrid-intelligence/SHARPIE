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

function setupDom() {
  document.body.innerHTML = `
    <img id="image">
    <div id="loading_div"></div>
    <ul id="details"></ul>
    <div id="waiting_for_input_keyboard"></div>
    <div id="waiting_for_input_text"></div>
  `;
}

function sendServerMessage(message) {
  websocket.onmessage({ data: JSON.stringify(message) });
}

function submitInstruction(instruction) {
  document.dispatchEvent(
    new CustomEvent("instruction-submit", {
      detail: { instruction },
    })
  );
}

beforeAll(async () => {
  vi.stubGlobal("WebSocket", MockWebSocket);
  vi.stubGlobal("ws_setting", "ws");
  vi.stubGlobal("clearAllVisualFeedback", vi.fn());

  // Set globals required when websocket.js handles messages.
  Object.assign(globalThis, {
    multipleInputs: false,
    waitForInputs: false,
    textualInputs: false,
    inputsForwarded: [],
    inputsMapping: {
      default: "DEFAULT",
      a: "ACTION_A",
      b: "ACTION_B",
    },
  });

  setupDom();

  ({ websocket } = await import(
    "../../../../../../sharpie/webserver/experiment/static/experiment/js/websocket.js"
  ));
});

beforeEach(() => {
  setupDom();

  Object.assign(globalThis, {
    multipleInputs: false,
    waitForInputs: false,
    textualInputs: false,
    inputsForwarded: [],
    inputsMapping: {
      default: "DEFAULT",
      a: "ACTION_A",
      b: "ACTION_B",
    },
  });

  MockWebSocket.instance.send.mockClear();
  MockWebSocket.instance.close.mockClear();
  globalThis.clearAllVisualFeedback.mockClear();

  // Reset the module's stored submitted instruction between tests.
  submitInstruction(null);
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

afterAll(() => {
  vi.unstubAllGlobals();
});

describe("websocket.js", () => {
  it("connects using the configured URL", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    expect(MockWebSocket.instance.url).toBe(
      `ws://${window.location.host}${window.location.pathname}`
    );
    expect(errorSpy).not.toHaveBeenCalled();

  });

  it("displays a received image and step, then sends the default action", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    sendServerMessage({
      image: "test-image-data",
      step: 7,
    });

    expect(document.getElementById("image").src).toBe(
      "data:image/jpeg;base64,test-image-data"
    );
    expect(document.getElementById("image").style.display).toBe("block");
    expect(document.getElementById("loading_div").style.display).toBe("none");
    expect(document.getElementById("details").textContent).toContain("Step 7");

    const sentMessage = JSON.parse(
      MockWebSocket.instance.send.mock.calls[0][0]
    );

    expect(sentMessage).toEqual({
      type: "private",
      action: "DEFAULT",
    });

    expect(errorSpy).not.toHaveBeenCalled();
  });

  it("does not send an action when the server message has no image", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    sendServerMessage({ step: 1 });

    expect(MockWebSocket.instance.send).not.toHaveBeenCalled();
    expect(MockWebSocket.instance.close).not.toHaveBeenCalled();

    expect(errorSpy).toHaveBeenCalled();

  });

  it("shows a server error and closes the WebSocket", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    sendServerMessage({ error: "Test server error" });

    expect(document.getElementById("image").style.display).toBe("none");
    expect(document.getElementById("loading_div").style.display).toBe("block");
    expect(document.getElementById("loading_div").textContent).toContain(
      "Test server error"
    );
    expect(MockWebSocket.instance.close).toHaveBeenCalledTimes(1);

    expect(errorSpy).not.toHaveBeenCalled();
  });

  it("waits for a keyboard action, sends it, and clears the forwarded input", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    vi.useFakeTimers();
    globalThis.waitForInputs = true;

    sendServerMessage({
      image: "test-image-data",
      step: 1,
    });

    expect(MockWebSocket.instance.send).not.toHaveBeenCalled();
    expect(
      document.getElementById("waiting_for_input_keyboard").style.display
    ).toBe("block");

    globalThis.inputsForwarded = ["a"];
    await vi.advanceTimersByTimeAsync(100);

    const sentMessage = JSON.parse(
      MockWebSocket.instance.send.mock.calls[0][0]
    );

    expect(sentMessage.action).toBe("ACTION_A");
    expect(globalThis.inputsForwarded).toEqual([]);
    expect(
      document.getElementById("waiting_for_input_keyboard").style.display
    ).toBe("none");
    expect(globalThis.clearAllVisualFeedback).toHaveBeenCalled();

    expect(errorSpy).not.toHaveBeenCalled();

  });

  it("waits for a text instruction and sends it", async () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    vi.useFakeTimers();
    globalThis.waitForInputs = true;
    globalThis.textualInputs = true;

    sendServerMessage({
      image: "test-image-data",
      step: 1,
    });

    expect(MockWebSocket.instance.send).not.toHaveBeenCalled();
    expect(
      document.getElementById("waiting_for_input_text").style.display
    ).toBe("block");

    submitInstruction("a");
    await vi.advanceTimersByTimeAsync(100);

    const sentMessage = JSON.parse(
      MockWebSocket.instance.send.mock.calls[0][0]
    );

    expect(sentMessage.action).toBe("a");
    expect(
      document.getElementById("waiting_for_input_text").style.display
    ).toBe("none");
    expect(errorSpy).not.toHaveBeenCalled();

  });

  it("uses a submitted text instruction once, then falls back to the default", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    globalThis.textualInputs = true;

    submitInstruction("a");
    sendServerMessage({ image: "image-1", step: 1 });
    sendServerMessage({ image: "image-2", step: 2 });

    const sentActions = MockWebSocket.instance.send.mock.calls.map(
      ([message]) => JSON.parse(message).action
    );

    expect(sentActions).toEqual(["a", "DEFAULT"]);
    expect(errorSpy).not.toHaveBeenCalled();

  });

  it("shows the completion message and closes the WebSocket", () => {
    const logSpy = vi.spyOn(console, "log").mockImplementation(() => {});
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    sendServerMessage({
      image: "test-image-data",
      step: 8,
      terminated: true,
      completed: true,
    });

    expect(document.getElementById("loading_div").textContent).toContain(
      "This experiment is completed"
    );
    expect(MockWebSocket.instance.close).toHaveBeenCalledTimes(1);

    expect(errorSpy).not.toHaveBeenCalled();
    expect(logSpy).toHaveBeenCalled();
  });

  it("shows the restart message when an episode ends without completion", () => {
    const logSpy = vi.spyOn(console, "log").mockImplementation(() => {});
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    sendServerMessage({
      image: "test-image-data",
      step: 8,
      truncated: true,
    });

    expect(document.getElementById("loading_div").textContent).toContain(
      "Episode finished"
    );
    expect(document.getElementById("loading_div").textContent).toContain(
      "Restart"
    );
    expect(MockWebSocket.instance.close).toHaveBeenCalledTimes(1);

    expect(errorSpy).not.toHaveBeenCalled();
    expect(logSpy).toHaveBeenCalled();
  });
});