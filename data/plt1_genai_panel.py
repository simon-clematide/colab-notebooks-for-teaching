"""Interactive prompt comparison panel for plt1_generative_ai.ipynb."""

import json
import os
from html import escape
from urllib import error, request

import ipywidgets as w
from IPython.display import display

import llm


def live_reply(messages, model=None):
    """Send a chat completion request using the SwissAI key and return the text."""
    model = model or llm.MODEL
    key = os.environ.get("SWISSAI_RESEARCH_API_KEY")
    if not key:
        from google.colab import userdata
        key = userdata.get("SWISSAI_RESEARCH_API_KEY")
    endpoint = llm.BASE_URL.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "chat_template_kwargs": {"thinking": False},
    }
    req = request.Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with request.urlopen(req, timeout=60) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def prompt_panel(presets, initial_text, check=None):
    """Display an interactive panel to edit instructions, send requests, and compare replies."""
    wide = w.Layout(width="100%")
    choice = w.Dropdown(options=list(presets), description="Task")
    instruction = w.Textarea(value=presets[choice.value], rows=3, layout=wide)
    passage = w.Textarea(value=initial_text, placeholder="Paste the source text here", rows=6, layout=wide)
    pasted = w.Textarea(placeholder="Paste a classroom reply here", rows=2, layout=wide)
    preview, live, manual = [
        w.Button(description=name)
        for name in ("Preview request", "Run live", "Compare pasted reply")
    ]
    status, comparison = w.HTML(), w.HTML()
    history = []

    def messages():
        return [
            {"role": "system", "content": instruction.value},
            {"role": "user", "content": passage.value},
        ]

    def show(value):
        return "<pre style='white-space:pre-wrap'>" + escape(value) + "</pre>"

    def act(button):
        if not passage.value.strip() or not instruction.value.strip():
            status.value = "Enter both the instruction and the user message."
            return
        sent = messages()
        status.value = show(json.dumps(sent, indent=2, ensure_ascii=False))
        if button is preview:
            return
        if button is manual and not pasted.value.strip():
            status.value += "Paste a reply to compare first."
            return
        live.disabled = True
        try:
            reply = live_reply(sent) if button is live else pasted.value
            if not isinstance(reply, str) or not reply.strip():
                status.value += "The model returned no text. Try again."
                return
            origin = llm.MODEL if button is live else "Pasted classroom reply"
            result = check(reply, sent[1]["content"]) if check else ""
            history.append((origin, sent, reply, result))
            cards = []
            for label, prompt, answer, feedback in history[-2:]:
                cards.append(
                    "<section style='flex:1;min-width:220px'><b>" + escape(label)
                    + "</b>" + show(answer) + escape(feedback)
                    + "<details><summary>Request behind this reply</summary>"
                    + show(json.dumps(prompt, indent=2, ensure_ascii=False))
                    + "</details></section>"
                )
            comparison.value = "<div style='display:flex;gap:1em;flex-wrap:wrap'>" + "".join(cards) + "</div>"
        except error.HTTPError as exc:
            status.value += f"Request failed (HTTP {exc.code}). Check the key, quota and model."
        except Exception as exc:
            status.value += f"Live call unavailable ({type(exc).__name__}). Check your Swiss AI key and connection, or compare a pasted reply."
        finally:
            live.disabled = False

    choice.observe(lambda change: setattr(instruction, "value", presets[change["new"]]), names="value")
    for button in (preview, live, manual):
        button.on_click(act)
    display(w.VBox([
        choice,
        w.Label("System instruction"),
        instruction,
        w.Label("User message"),
        passage,
        w.HBox([preview, live]),
        status,
        pasted,
        manual,
        comparison,
    ]))
