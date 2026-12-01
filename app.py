import asyncio
import contextlib

import gradio as gr
from dotenv import load_dotenv
from research_manager import REGISTRY, InvalidReply, ResearchSession
from styles import CSS, JS, EXAMPLES, HEADER_HTML

load_dotenv(override=True)

# Manager runs belong to the server, not to one page: each runs as a background task and the page shows
# whichever conversation is selected (refreshed by a timer). So a running conversation never takes over
# the view of another one, and closing the page does not leave a half-finished run behind (it continues
# to a stable state and stays limited by the run limits; Cancel stops it).
# Every handler that touches a session is `async def`, so it runs on the event loop that runs the
# research (Gradio runs plain `def` handlers on a worker thread, where asyncio objects are not safe).
_BACKGROUND: set[asyncio.Task] = set()


async def _launch(session: ResearchSession, updates) -> None:
    """Validate by taking the first step here (InvalidReply is raised before anything runs), then
    finish the run in the background."""
    await updates.__anext__()

    async def consume():
        async with contextlib.aclosing(updates) as gen:
            async for _ in gen:
                pass

    def done(task: asyncio.Task) -> None:
        _BACKGROUND.discard(task)
        if not task.cancelled() and task.exception() is not None:
            error = task.exception()
            session.log.append(f"Internal error after the run: {type(error).__name__}: {error}")
            if session.state.status == "working":
                session._fail(f"Internal error: {type(error).__name__}: {error}")
            session._save_log()  # the saved state must match what the page shows

    task = asyncio.create_task(consume())
    _BACKGROUND.add(task)
    task.add_done_callback(done)


def _ids(session: ResearchSession | None) -> dict:
    """The research and question the page is showing; replies are routed by these IDs."""
    if session is None:
        return {}
    pending = session.state.pending_question
    return {"conversation_id": session.conversation_id, "research_id": session.state.research_id,
            "question_id": pending.question_id if pending else None,
            "plan_version": pending.plan_version if pending else None,
            "send_id": session.state.pending_send.send_id if session.state.pending_send else None}


def _view(session: ResearchSession | None):
    """report markdown, tool log markdown, shown IDs (refreshed by the timer)."""
    body = session.render() if session else "Start a new research or pick a conversation."
    return body, (session.render_tool_log() if session else ""), _ids(session)


def _notice(note: str = "") -> str:
    """Result of the user's last action. The timer never overwrites it, so a refusal stays visible."""
    return f"> {note}" if note else ""


def _labels():
    return [label for label, _ in REGISTRY.choices()]


def _list(selected: str | None):
    return gr.update(choices=REGISTRY.choices(), value=selected)


async def start_research(query: str, request: gr.Request | None = None):
    if not query.strip():
        return (*_view(None), _notice("Type a research question first."), _list(None))
    session = REGISTRY.create(query.strip(), client_id=getattr(request, "session_hash", None))
    if session.state.usage.manager_runs == 0 and not session._running and session.state.status == "working":
        await _launch(session, session.start())
    else:
        return (*_view(session), _notice("This research was already started by the first click."), _list(session.conversation_id))
    return (*_view(session), _notice(), _list(session.conversation_id))


async def show_conversation(conversation_id: str | None):
    return _view(REGISTRY.get(conversation_id))


def _reply(kind: str):
    async def handler(text: str, shown: dict):
        session = REGISTRY.get((shown or {}).get("conversation_id"))
        if session is None:
            return (*_view(None), _notice("Pick a conversation first."), text)
        try:
            await _launch(session, session.answer(shown.get("research_id"), shown.get("question_id"), kind, text,
                                                  shown_plan_version=shown.get("plan_version")))
            return (*_view(session), _notice(), "")
        except InvalidReply as error:  # only a rejected reply; errors during the run are shown as a failed state
            return (*_view(session), _notice(str(error)), text)
    return handler


def _send_decision(approve: bool):
    async def handler(shown: dict, recipient: str = ""):
        session = REGISTRY.get((shown or {}).get("conversation_id"))
        if session is None:
            return (*_view(None), _notice("Pick a conversation first."), recipient)
        try:
            await session.decide_send(shown.get("research_id"), shown.get("send_id"), approve, recipient if approve else None)
            record = session.state.sends[-1] if session.state.sends else None
            if not approve or record is None:
                note = "Send rejected; the report stays here."
            elif record.result == "sent":
                note = f"Sent to {record.recipient}."
            elif record.result == "simulated":
                note = f"Approved in simulation for {record.recipient}: nothing was sent."
            else:
                note = f"Sending to {record.recipient} failed: {record.error}. The report stays here."
            return (*_view(session), _notice(note), "")
        except InvalidReply as error:
            return (*_view(session), _notice(str(error)), recipient)
    return handler


async def cancel_research(shown: dict):
    session = REGISTRY.get((shown or {}).get("conversation_id"))
    if session is None:
        return (*_view(None), _notice("Pick a conversation first."))
    try:
        session.cancel()
        return (*_view(session), _notice("Cancel requested."))
    except InvalidReply as error:
        return (*_view(session), _notice(str(error)))


with gr.Blocks(title="Deep Research") as ui:
    gr.HTML(HEADER_HTML)
    shown_ids = gr.State({})
    timer = gr.Timer(1.0)

    with gr.Row():
        conversation_dropdown = gr.Dropdown(label="Conversation", choices=[], value=None, scale=4, interactive=True)
        refresh_button = gr.Button("Refresh list", scale=1)

    with gr.Row(elem_classes="dr-query-row"):
        query_textbox = gr.Textbox(
            placeholder="Type a research question to start a new research...",
            show_label=False,
            container=False,
            autofocus=True,
            elem_id="dr-query",
            scale=5,
        )
        run_button = gr.Button("New research", variant="primary", elem_id="dr-run", scale=1)

    gr.HTML('<div class="dr-examples-label">Try one</div>')
    gr.Examples(examples=EXAMPLES, inputs=query_textbox, elem_id="dr-examples")

    notice = gr.Markdown()
    report = gr.Markdown(elem_id="dr-report")

    with gr.Group():
        answer_textbox = gr.Textbox(placeholder="Your answer to the open question (free text or one of the options)...", show_label=False, lines=2)
        with gr.Row():
            submit_button = gr.Button("Submit answer", variant="primary")
            approve_button = gr.Button("Approve plan")
            assume_button = gr.Button("Proceed on assumptions")
            cancel_button = gr.Button("Cancel research", variant="stop")
        with gr.Row():
            recipient_textbox = gr.Textbox(label="Recipient", placeholder="Optional: send to this address instead (leave empty for the address shown in the send offer)", scale=3)
            approve_send_button = gr.Button("Approve send", scale=1)
            reject_send_button = gr.Button("Reject send", scale=1)

    with gr.Accordion("Tool-call log (action, rationale, input, output, status)", open=False):
        tool_log = gr.Markdown()

    view = [report, tool_log, shown_ids]
    shown_labels = gr.State([])

    async def tick(selected, labels):
        """Refresh the selected conversation; rebuild the list only when a label (with its status) changed."""
        current = _labels()
        dropdown = gr.skip() if current == labels else _list(selected)
        return (*await show_conversation(selected), dropdown, current)

    async def pick(selected):
        return (*await show_conversation(selected), _notice())

    async def refresh(selected):
        return (*await show_conversation(selected), _notice(), _list(selected))

    start_io = dict(inputs=[query_textbox], outputs=view + [notice, conversation_dropdown], concurrency_limit=None)
    clear_recipient = dict(fn=lambda: "", inputs=None, outputs=[recipient_textbox])
    # The Recipient box belongs to the conversation on screen: it is cleared whenever another one is shown.
    run_button.click(start_research, **start_io).then(**clear_recipient)
    query_textbox.submit(start_research, **start_io).then(**clear_recipient)
    conversation_dropdown.input(pick, inputs=[conversation_dropdown], outputs=view + [notice]).then(**clear_recipient)
    refresh_button.click(refresh, inputs=[conversation_dropdown], outputs=view + [notice, conversation_dropdown]).then(**clear_recipient)
    timer.tick(tick, inputs=[conversation_dropdown, shown_labels], outputs=view + [conversation_dropdown, shown_labels], show_progress="hidden")
    reply_io = dict(inputs=[answer_textbox, shown_ids], outputs=view + [notice, answer_textbox], concurrency_limit=None)
    submit_button.click(_reply("answer"), **reply_io)
    answer_textbox.submit(_reply("answer"), **reply_io)
    approve_button.click(_reply("approve_plan"), **reply_io)
    assume_button.click(_reply("assume"), **reply_io)
    cancel_button.click(cancel_research, inputs=[shown_ids], outputs=view + [notice], concurrency_limit=None)
    send_io = dict(inputs=[shown_ids, recipient_textbox], outputs=view + [notice, recipient_textbox], concurrency_limit=None)
    approve_send_button.click(_send_decision(True), **send_io)
    reject_send_button.click(_send_decision(False), **send_io)

if __name__ == "__main__":
    ui.launch(css=CSS, js=JS, theme=gr.themes.Base())
