"""The window spec: what the gate reads as the recent conversation and the
search query."""
from memory.turn_context import Message
from memory.turn_context._window import WINDOW, build_window


def _m(role, n, ch="x"):
    return Message(role=role, content=ch * n)


def test_the_spec_values():
    assert (WINDOW.messages, WINDOW.conversation_chars) == (6, 12_000)
    assert (WINDOW.query_tail_chars, WINDOW.query_max_chars) == (3_000, 4_000)


def test_messages_render_as_role_content_in_time_order():
    w = build_window([Message("user", "hi"), Message("agent", "hello")], "next?")
    assert w.conversation == "USER: hi\n\nAGENT: hello"


def test_only_the_last_six_messages_are_read():
    msgs = [Message("user", f"m{i}") for i in range(8)]
    assert build_window(msgs, "q").conversation.split("\n\n") == [f"USER: m{i}" for i in range(2, 8)]


def test_whole_messages_are_taken_newest_first_up_to_the_budget():
    # "USER: " + 5994 and "AGENT: " + 5993 render 6000 each: the newest two fit
    # 12,000 exactly (separators are not counted), the third does not.
    msgs = [_m("user", 1, "a"), _m("agent", 5993, "b"), _m("user", 5994, "c")]
    conv = build_window(msgs, "q").conversation
    assert conv == f"AGENT: {'b' * 5993}\n\nUSER: {'c' * 5994}"


def test_one_message_over_budget_is_cut_from_the_end():
    conv = build_window([_m("user", 5, "a"), _m("agent", 20_000, "b")], "q").conversation
    assert conv == "b" * 12_000


def test_an_older_long_message_stops_the_walk_without_a_cut():
    conv = build_window([_m("user", 20_000, "a"), Message("agent", "ok")], "q").conversation
    assert conv == "AGENT: ok"


def test_the_query_is_the_conversation_tail_plus_the_request_capped():
    w = build_window([_m("user", 9000, "a")], "r" * 2000)
    assert w.search_query == ("a" * 3000) + "\n" + ("r" * 999)
    assert len(w.search_query) == 4000


def test_an_empty_session_queries_with_the_request_alone():
    w = build_window([], "what now?")
    assert (w.conversation, w.search_query) == ("", "\nwhat now?")
