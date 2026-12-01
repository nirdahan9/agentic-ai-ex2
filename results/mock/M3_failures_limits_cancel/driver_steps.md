> **MOCK SEARCH.** The manager agent and the planner/writer agents are real LLM calls, but the web search results in this run are mock data (titles start with [MOCK], URLs are mock.example). This is not evidence of real research quality.

# Driver steps — M3_failures_limits_cancel

1. limits for this conversation: max_searches=4, max_retries=1; mock search: 1st call times out, 2nd is empty, then results
2. point A (plan vNone) asked: ['What is your main goal for this research?', 'What education setting should I focus on?', 'What geographic scope do you want?'] → answer: 'Higher education, global, last three years; overview for university leaders.'
3. point B (plan v1) asked: ['Which direction should I keep in the plan?'] → approve_plan: ''
4. send offer `m-921e18a3` (Email — SIMULATION (the message is shown, nothing is sent)) → Reject send
5. stopped: status=completed failure=''
6. Cancel clicked while running (status=working, manager running=True, search agent calls started in this conversation=5, searches finished=0)
7. after cancel: status=cancelled
