import gradio as gr
from dotenv import load_dotenv
from research_manager import InvalidReply, ResearchSession
from styles import CSS, JS, EXAMPLES, HEADER_HTML

load_dotenv(override=True)


async def run(query: str, session: ResearchSession | None):
    """Start a new research. (One conversation at a time for now; separate conversations come with section 3.)"""
    if not query.strip():
        yield "Type a research question first.", session
        return
    session = ResearchSession(query.strip())
    async for status_update in session.start():
        yield status_update, session


def _reply(kind: str):
    async def handler(text: str, session: ResearchSession | None):
        if session is None or session.state.pending_question is None:
            yield (session.render() if session else "") + "\n\n> There is no question waiting for an answer.", session, text
            return
        question_id = session.state.pending_question.question_id
        try:
            async for status_update in session.answer(question_id, kind, text):
                yield status_update, session, ""
        except InvalidReply as error:  # only a rejected reply; errors during the run are not hidden here
            yield session.render() + f"\n\n> {error}", session, text
    return handler


with gr.Blocks(title="Deep Research") as ui:
    gr.HTML(HEADER_HTML)
    session_state = gr.State(None)

    with gr.Row(elem_classes="dr-query-row"):
        query_textbox = gr.Textbox(
            placeholder="Type a research question...",
            show_label=False,
            container=False,
            autofocus=True,
            elem_id="dr-query",
            scale=5,
        )
        run_button = gr.Button("Investigate", variant="primary", elem_id="dr-run", scale=1)

    gr.HTML('<div class="dr-examples-label">Try one</div>')
    gr.Examples(examples=EXAMPLES, inputs=query_textbox, elem_id="dr-examples")

    report = gr.Markdown(elem_id="dr-report")

    with gr.Group():
        answer_textbox = gr.Textbox(placeholder="Your answer to the open question (free text or one of the options)...", show_label=False, lines=2)
        with gr.Row():
            submit_button = gr.Button("Submit answer", variant="primary")
            approve_button = gr.Button("Approve plan")
            assume_button = gr.Button("Proceed on assumptions")
            cancel_button = gr.Button("Cancel research", variant="stop")

    run_button.click(run, inputs=[query_textbox, session_state], outputs=[report, session_state])
    query_textbox.submit(run, inputs=[query_textbox, session_state], outputs=[report, session_state])
    reply_io = dict(inputs=[answer_textbox, session_state], outputs=[report, session_state, answer_textbox])
    submit_button.click(_reply("answer"), **reply_io)
    answer_textbox.submit(_reply("answer"), **reply_io)
    approve_button.click(_reply("approve_plan"), **reply_io)
    assume_button.click(_reply("assume"), **reply_io)
    cancel_button.click(_reply("cancel"), **reply_io)


if __name__ == "__main__":
    ui.launch(css=CSS, js=JS, theme=gr.themes.Base())
