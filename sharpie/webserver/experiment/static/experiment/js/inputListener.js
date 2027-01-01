// Feedback CSS class constants
const FeedbackClass = Object.freeze({
    SHOW: 'show',
    ACTION: 'action'
});

const ALL_FEEDBACK_CLASSES = Object.freeze(Object.values(FeedbackClass));

// Key display uses keyDisplayMap from backend (config-driven, no hardcoding)

// Visual feedback functions
function showKeyPressed(key) {
    const keyElement = document.querySelector('.keyboard-key[data-key="' + key + '"]');
    if (keyElement) {
        keyElement.classList.add('pressed');
    }
}

function hideKeyPressed(key) {
    const keyElement = document.querySelector('.keyboard-key[data-key="' + key + '"]');
    if (keyElement) {
        keyElement.classList.remove('pressed');
    }
}

function showFeedback(key) {
    const feedbackElement = document.querySelector('.key-feedback[data-feedback="' + key + '"]');
    if (!feedbackElement) return;

    // Clear existing classes
    feedbackElement.classList.remove(...ALL_FEEDBACK_CLASSES);

    // Unified feedback: show label from config (works for both action and reward experiments)
    var displayLabel = key;
    if (typeof keyDisplayMap !== 'undefined' && keyDisplayMap && keyDisplayMap[key] && keyDisplayMap[key].label) {
        displayLabel = keyDisplayMap[key].label;
    } else if (key === ' ') {
        displayLabel = 'Space';
    }
    feedbackElement.textContent = displayLabel;
    feedbackElement.classList.add(FeedbackClass.ACTION);

    feedbackElement.classList.add(FeedbackClass.SHOW);

    // Auto-hide feedback after delay
    setTimeout(function() {
        feedbackElement.classList.remove(FeedbackClass.SHOW);
    }, 500);
}

// Clear all visual feedback (used when inputs are cleared)
function clearAllVisualFeedback() {
    var elements = document.querySelectorAll('.keyboard-key.pressed');
    for (var i = 0; i < elements.length; i++) {
        elements[i].classList.remove('pressed');
    }
}

// If a key is pressed
document.addEventListener('keydown', function(event) {
    //console.debug("[input listener] Key pressed for:", event.key, "Repeat:", event.repeat);
    //console.debug("[input listener] inputsForwarded: ", inputsForwarded.length, " inputsForwarded: ", inputsForwarded);
    const input = event.key;

    // If textualInputs is enabled, we allow typing into text boxes and contenteditable elements
    // Textual Inputs takes precedence over listened inputs and takes priority
    if (textualInputs &&  event.target instanceof HTMLElement &&
        (event.target.matches("input, textarea") || event.target.isContentEditable) ) {
        return;
    }

    // Check if the input is in the list of listened inputs
    // If not, we ignore it immediately and do not prevent default behavior
    if (!inputsListened.includes(input)) return;
    // Prevent default behavior for listened keys
    // This is important to avoid unwanted scrolling or other browser actions
    event.preventDefault();

    if (!multipleInputs && inputsForwarded.length > 0) {
        // A single-input action is still pending; drop this press.
        event.stopImmediatePropagation();
        return;
    }

    // For both single-input and multiple-input actions, 
    // we only want to register the first press of a key until it is released
    if (inputsForwarded.includes(input)) {
        // The key has already been forwarded, so we ignore this until released and actioned.
        event.stopImmediatePropagation();
        return;
    }

    // If the key is being held down, we ignore it (to avoid repeated events)
    // This is important for single-input actions, where we only want to register the first press
    // But disabled here to allow user to hold down a key for multiple single-input actions 
    // (e.g., holding down a key to keep moving in a game - eg: mountain car)
    // if (event.repeat) return;

    // Applicable for both single-input and multiple-input actions: we forward the input if it is not already forwarded
    if (!inputsForwarded.includes(input)) {
        inputsForwarded.push(input);
        // console.debug("[inputListener] Adding inputsForwarded: ", inputsForwarded.length, " inputsForwarded: ", inputsForwarded);
        showKeyPressed(input);
        showFeedback(input);
    }
    // Use capture phase to ensure we catch the event before it reaches other listeners
}, { capture: true });

// If a key is up we remove it
document.addEventListener('keyup', function(event) {
    var index = inputsForwarded.indexOf(event.key);
    if (index > -1) {
        //inputsForwarded.splice(index, 1);
        hideKeyPressed(event.key);
    }
});