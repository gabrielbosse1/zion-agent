---
name: desktop-ui
description: The PyQt6 desktop application - layout, wording, states and threads. Use when changing anything in src/zion_agent/ui.
---

# Desktop interface

This is a tool for someone operating a robot. Clear, steady and predictable comes first.

## Design

- Put the state of the robot and the emergency stop where they are always visible.
- One main action per area. Dangerous actions look different and sit apart.
- Use the controls and colours in `ui/widgets.py` and `ui/theme.py`. Colour is never the only signal.
- Say what happened and what to do: "Camera not found. Connect it and press Refresh."
- Design the empty, loading, failed and unavailable states, not only the working one.
- Never show a finished command as a successful task. Show "not verified yet".
- Everything must work by keyboard and fit in 1180 x 760.

## Code

- Slow work goes through `TaskRunner.submit`. Widgets change only in its callbacks.
- Buttons call the same tools as models do. No robot logic in the interface.
- Settings forms are built from the configuration's own definitions. Do not repeat a default,
  range or option list. An option the form does not know must be kept, not replaced.
- Refresh status first and write the result message last, or the refresh hides it.

## Test

`tests/test_ui.py` runs without a display. Test what the user sees: the text, the enabled state and
the saved value. Then open the page yourself with `scripts/start.sh --page "Configuration"`.
