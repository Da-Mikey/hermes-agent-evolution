"""A reply that waits on the user is a completed turn — no "Continue now" re-prompt.

Backport of upstream commits ``7d505534cb a4178a4804 e269bf2f95 bfff9eed6b 644a8131f9``
("a reply that waits for the user no longer gets a Continue-now re-prompt" and its four
follow-ups). The wording rules live in ``agent/intent_ack_wording.py``, verbatim from
upstream; this file carries the upstream acceptance cases that apply to this tree's
detector shape (``looks_like_codex_intermediate_ack`` here predates upstream's terse
log-style path, so cases that only that path catches are not listed).

A re-prompt is a synthetic user row saying "Continue now", so sending one after a reply
that waits for the user hands the model an authorization the user never gave.
"""

from types import SimpleNamespace

from agent.agent_runtime_helpers import (
    looks_like_codex_intermediate_ack,
    trailing_continue_intent,
)


def _agent(mode="auto", api_mode="codex_responses"):
    return SimpleNamespace(
        _intent_ack_continuation=mode,
        api_mode=api_mode,
        model="anthropic/claude-sonnet-4",
        _strip_think_blocks=lambda c: c,
    )


def _reprompted(text, *, require_workspace=True):
    msgs = [{"role": "user", "content": "status noted"}]
    return trailing_continue_intent(text) or looks_like_codex_intermediate_ack(
        _agent(), "status noted", text, msgs, require_workspace=require_workspace
    )


_WAITS_ON_USER = (
    "Say \"fetch record 3\" and I'll run it from the repo. I'll then check it and report back.",
    "In Finder, open iCloud Drive → Test files. Let me know when that folder is open.",
    "I can scan the repository for that. Shall I proceed? I'll then review the files.",
    "Once you approve, I'll inspect the repository files. Then I'll report back.",
    "I'll fix the path in the repo. Which branch should I use?",
    "Completed: options A and B are ready in the repo. Next, I will wait for your decision.",
    "I'll run one read-only retrieval for the project. I'll wait for your approval before running the retrieval.",
    "I'll check the repo once you send me the branch name.",
    "I'll fix the path in the repo. Which branch do you prefer?\n- main\n- dev",
    "I'll fix the repo files. Let me know if you want me to proceed.",
    # The approval covers the announced step itself.
    "I'll inspect the project files. I'll wait for your approval before inspecting the files.",
    "I'll fix the repo files. I won't fix them until you approve.",
    # Waiting in the meantime is not work.
    "Give me a go and I'll inspect the repo. I'll wait for your reply in the meantime.",
    # Shapes the stall guard sees first.
    "Once you approve, I will now inspect the repo.",
    "Next, I will fix the repo files after you confirm.",
    "Next, I will need your approval before I inspect the repo.",
    "I will wait for your decision. Next, I will run the project tests.",
)

_STILL_ANNOUNCES = (
    "I'll inspect the files first. Once you approve the plan, I'll make the edits.",
    "I'll review the repo without changing anything until you approve.",
    "The bug appears when you reply to a message. I'll check the repo files now.",
    "Give me a go when the name is settled. In the meantime, I'll scan the repo files.",
    "I'll inspect the repo now. I'll deploy when you're ready.",
    "I'll inspect the repo now, but I won't run the migration until you approve.",
    "I will now check the project logs and wait for your decision.",
    # An approval that covers only a later step.
    "I'll inspect the project now. I'll wait for your approval before making changes.",
    "I'll check the repo first. I won't proceed with the deployment until you approve it.",
    "I'll inspect the repo now. Let me know if you want a full write-up as well.",
    # Quoted interface text and bug descriptions are not requests to the user.
    "I'll check the repo for the string “Please confirm your email”.",
    "I'll run the tests in the repo that fail when you confirm the dialog.",
)


def test_a_reply_waiting_on_the_user_is_final_and_announced_work_is_not():
    """A re-prompt after a hand-off reads as the user's go-ahead."""
    for text in _WAITS_ON_USER:
        assert not _reprompted(text), text
    for text in _STILL_ANNOUNCES:
        assert _reprompted(text), text


def test_explicit_approval_request_ends_turn():
    """An ask-for-go response must not be converted into tool authorization."""
    user = "check the current status of the server"
    reply = "I will inspect it first. Give me a clear go for that check, or steer the scope."
    assert not looks_like_codex_intermediate_ack(
        _agent(), user, reply, [{"role": "user", "content": user}], require_workspace=True
    )


def test_unapproved_planning_reply_still_continues():
    assert _reprompted("Let me inspect the repository files first.") is True


def test_markers_match_words_not_fragments():
    """"repo" is not in "report", "read" is not in "bread"."""
    assert not _reprompted("I'll check the report and the profiles page.")
    assert not _reprompted(
        "Options: bread maker, kettle. I'll provide a comparison table.", require_workspace=False
    )
    for text in ("I'll check the repos.", "I'll be reading repo_root.", "Let me re-read the monorepo path."):
        assert _reprompted(text), text
