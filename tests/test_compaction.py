"""Context management: one byte measure, tool output cut once on arrival, the fixed parts budgeted first, old outputs
masked before anything is summarised, and the request size checked before every send."""

import io
import json
import os
import urllib.error

import pytest

from olas_ocb_agent.agent import (
    CUT_FOR_SUMMARY,
    KEEP_OUTPUTS,
    MASKED_RE,
    OBSERVATION,
    SUMMARY_HEAD,
    SUMMARY_MAX,
    SUMMARY_RETRY,
    UI,
    Agent,
    AgentConfig,
    Session,
    _share,
    cut_output,
    is_request,
    mask,
)
from olas_ocb_agent.model import ConnectModel, ContextTooLarge, ScriptedModel
from olas_ocb_agent.shell import ELIDED, MAX_OUTPUT

PRICE = 0.001  # USD Connect bills for each completion


def _refused(message):
    """Connect's not-charged refusal that a resend would meet again: the call fails at once, nothing paid."""
    body = {"error": {"type": "connect_not_charged", "code": "mech-not-sent-final", "message": message}}
    return urllib.error.HTTPError(
        "http://connect/v1/chat/completions", 502, message, {}, io.BytesIO(json.dumps(body).encode())
    )


class Mech:
    """The chat mech through Connect, as a double of one attempt (`ConnectModel._send`): a summary request gets
    `summary` (or fails, unpaid), any other gets `reply`. Records each request's messages."""

    def __init__(self, reply="```bash\ncat big\n```", summary="SUMMARY: kept"):
        self.reply, self.summary, self.prompts, self.summaries = reply, summary, [], 0

    def answer(self, msgs) -> str | None:
        if "Summarise the conversation" in msgs[-1]["content"]:
            self.summaries += 1
            if self.summary is None:
                raise _refused("mech down")
            return self.summary
        return self.reply(msgs) if callable(self.reply) else self.reply

    def send(self, body: bytes, key: str):
        msgs = json.loads(body)["messages"]
        self.prompts.append(msgs)
        content = self.answer(msgs)
        return {}, json.dumps({"choices": [{"message": {"content": content}}], "usage": {"cost": PRICE}}).encode()

    def sizes(self):
        return [len(json.dumps(p)) for p in self.prompts]


def chat(m: Mech, budget: float | None = None) -> ConnectModel:
    """A connect: model whose Connect is the double `m`."""
    model = ConnectModel("chat@gnosis", "http://connect", "t", budget)
    model._send = m.send
    return model


class Shell:
    def __init__(self, output, home=None, rc=0):
        self.cwd, self.output, self.rc = "/", output, rc
        if home:
            self.home = str(home)

    def run(self, cmd):
        return {"output": self.output, "returncode": self.rc}


def obs(output, rc=0):
    return OBSERVATION.format(rc=rc, timeout="", output=output)


def obs_msg(output, rc=0, **extra):
    """An observation as the agent logs it: tagged, so it can be masked."""
    return {"role": "user", "content": obs(output, rc), "observation": True, **extra}


@pytest.mark.parametrize("unit", ["a", '"', "\n", "漢", "😀"])
def test_output_is_cut_to_its_head_and_tail_in_serialized_bytes(unit):
    text = "START" + unit * 50_000 + "END"
    out = cut_output(text, 12_000, "the rest is elsewhere")
    assert len(json.dumps(out)) - 2 <= 12_000 and out.startswith("START") and out.endswith("END")
    assert out.count("[... cut to its head and tail") == 1 and "the rest is elsewhere" in out
    assert cut_output("short", 12_000, "x") == "short"
    assert _share([5, 1, 3], 100) == 5 and _share([], 10) == 0 and _share([10, 10, 1], 9) == 4


def test_a_long_output_is_cut_once_on_arrival_and_saved_in_full(tmp_path):
    full = "漢" * 30_000 + "\nERROR: execution reverted"  # ~180 KB as JSON: the error is on the last line
    replies = iter(["```bash\nrun\n```", "done"])
    m = Mech(reply=lambda msgs: next(replies))
    a = Agent(model=chat(m), shell=Shell(full, home=tmp_path, rc=1), system_prompt="s")
    a.send("go")
    seen = a.messages[3]["content"]
    assert len(json.dumps(seen)) < 12_500 and "ERROR: execution reverted" in seen and seen.startswith("<returncode>1")
    (saved,) = (tmp_path / ".ocb-agent" / "outputs").iterdir()
    assert saved.read_text(encoding="utf-8") == full and f"the full output is in {saved.as_posix()} (" in seen
    a.shell = Shell(full)  # no directory of its own: cut all the same, and the note says so
    assert "could not be saved" in a._observation(a.shell.run("x"))
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / ".ocb-agent").write_text("a file, not a directory")  # nowhere to save it
    a.shell = Shell(full, home=blocked)
    assert "could not be saved" in a._observation(a.shell.run("x"))


@pytest.mark.skipif(os.name == "nt", reason="no dir_fd or O_NOFOLLOW on Windows: saved by path there")
@pytest.mark.parametrize("linked", [".ocb-agent", ".ocb-agent/outputs"])
def test_a_linked_outputs_directory_is_refused_and_nothing_is_written_outside(tmp_path, linked):
    home, outside = tmp_path / "home", tmp_path / "outside"
    (home / linked).parent.mkdir(parents=True)
    outside.mkdir()
    os.symlink(outside, home / linked)  # what a process the agent started could swap in at any moment
    a = Agent(model=chat(Mech()), shell=Shell("", home=home), system_prompt="s")
    assert "could not be saved" in a._observation({"output": "x" * 20_000, "returncode": 0})
    assert list(outside.iterdir()) == []


def test_the_note_says_when_the_shell_cut_the_output_first_and_only_the_newest_outputs_are_kept(tmp_path):
    a = Agent(model=chat(Mech()), shell=Shell("", home=tmp_path), system_prompt="s")
    guarded = "a" * 20_000 + f"\n[... 5 {ELIDED} (head, grep, tail) ...]\n" + "b" * 20_000
    note = a._observation({"output": guarded, "returncode": 0})
    assert f"already cut by the shell to {MAX_OUTPUT:,} characters" in note and "full output" not in note
    for _ in range(KEEP_OUTPUTS + 5):
        a._observation({"output": "x" * 20_000, "returncode": 0})
    assert len(list((tmp_path / ".ocb-agent" / "outputs").glob("*.txt"))) == KEEP_OUTPUTS


def test_old_outputs_are_masked_oldest_first_and_the_newest_two_kept(tmp_path):
    ids = [f"0x{i:040x}" for i in range(1, 6)] + ["0x" + "ab" * 32]
    m = Mech()
    a = Agent(model=chat(m), shell=None, system_prompt="sys", session=Session.new(tmp_path))
    a._add({"role": "user", "content": "go"})
    for i in range(9):
        a._add({"role": "assistant", "content": f"```bash\ncmd {i}\n```"})
        a._add(obs_msg(f"{ids[0]} {ids[0]} {' '.join(ids[1:])}\n" + "x" * 11_000, rc=i % 2))
    a._add({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {}}]})
    a._add({**obs_msg("y" * 11_000), "role": "tool", "tool_call_id": "c1"})
    before = [dict(x) for x in a.messages]
    a._fit(UI())
    masked = [i for i, x in enumerate(a.messages) if MASKED_RE.match(str(x.get("content")))]
    observations = [i for i, x in enumerate(before) if str(x.get("content")).startswith("<returncode>")]
    assert masked and masked == observations[: len(masked)] and len(masked) <= len(observations) - 2
    assert m.summaries == 0 and m.prompts == []  # masking is free: no model call
    stub = a.messages[masked[1]]["content"]
    assert stub.startswith("<returncode>1</returncode>") and "never resend a transaction" in stub
    assert stub.count("0x") == 4 and ids[0] in stub and ids[4] not in stub  # 4 distinct ids, in order
    unmasked = [i for i in range(len(before)) if i not in masked]
    assert all(a.messages[i] == before[i] for i in unmasked)  # user and assistant messages are never masked
    assert Session(a.session.path).replay()[0] == a.messages
    # a second pass: the stubs aren't masked again (no repeated markers), and the native tool pair stays whole
    for _ in range(6):
        a._add(obs_msg("z" * 11_000))
    a._fit(UI())
    (second,) = [e["at"] for e in a.session.events() if e["type"] == "mask"][1:]
    assert not set(second) & set(masked) and all(stub.count("<masked>") <= 1 for stub in map(str, a.messages))
    assert a.messages[-7]["tool_call_id"] == "c1" and a.messages[-8]["tool_calls"][0]["id"] == "c1"
    assert Session(a.session.path).replay()[0] == a.messages
    assert mask({"role": "user", "content": obs("ok")})["content"].endswith("for it.</masked>")  # no ids: none listed


def test_a_long_mech_session_masks_rarely_never_summarises_and_stays_under_the_cap(tmp_path):
    m = Mech()
    out = ("x" * 70 + ' "q" €\n') * 400  # ~32,000 characters, quotes and multibyte: cut to 12 KB on arrival
    sys = "sys " * 5000  # a 20 KB system prompt, as Pearl's
    a = Agent(model=chat(m), shell=Shell(out), system_prompt=sys, session=Session.new(tmp_path))
    a.config.step_limit = 60
    a.send("go")
    masks = [e for e in a.session.events() if e["type"] == "mask"]
    assert len(m.prompts) == 60 and max(m.sizes()) < 100_000 and m.summaries == 0
    assert not any("observation" in x for p in m.prompts for x in p)  # the tag is the log's, never sent
    assert 1 <= len(masks) <= 60 // 2  # a rare, large step, not a trim every step
    assert Session(a.session.path).replay()[0] == a.messages


def test_a_summary_keeps_the_first_task_the_latest_message_and_itself_verbatim(tmp_path):
    # a 30 KB system prompt and replies too long to mask: only a summary makes room, and it never wipes the summary
    m = Mech(reply="```bash\necho " + "y" * 8_000 + "\n```")
    sess = Session.new(tmp_path)
    a = Agent(model=chat(m), shell=Shell("ok"), system_prompt="s" * 30_000, session=sess)
    a.config.step_limit = 3
    a.send("first task")
    a.config.step_limit = 20
    a.send("latest instruction")
    assert a.n_compactions >= 2 and m.summaries == a.n_compactions and max(m.sizes()) < 100_000
    head = [x["content"] for x in a.messages[1:5]]
    assert head == ["first task", "latest instruction", f"{SUMMARY_HEAD}\nSUMMARY: kept", head[3]]
    assert Session(sess.path).replay()[0] == a.messages


def test_a_failed_summary_goes_on_cuts_older_replies_and_waits_before_the_next(tmp_path):
    m = Mech(summary=None)
    infos = []
    a = Agent(model=chat(m), shell=None, system_prompt="sys", session=Session.new(tmp_path))
    a._add({"role": "user", "content": "go"})
    for i in range(12):
        a._add({"role": "assistant", "content": f"{i}" + "x" * 8_000 + "END"})
    before = list(a.messages)
    a._fit(UI(on_info=infos.append))
    assert m.summaries == 1 and a.n_compactions == 0 and "the summary failed, going on without it" in infos[0]
    variable, free = a._budget()
    assert variable <= free / 2 and a.messages[:2] == before[:2] and a.messages[-2:] == before[-2:]
    assert all(x["content"].endswith("END") and "an older reply, cut" in x["content"] for x in a.messages[2:-2])
    assert Session(a.session.path).replay()[0] == a.messages  # the cut event replays
    for _ in range(12):
        a._add({"role": "assistant", "content": "y" * 8_000})
    a._fit(UI())  # over budget again, but no model call since the failure: no summary yet, the replies are cut
    assert m.summaries == 1 and a._budget()[0] <= a._budget()[1]


def test_a_failing_summary_is_tried_every_few_steps_not_every_step():
    # ~12 KB replies: with the newest 2 replies and outputs kept whole, the older replies are cut instead
    m = Mech(reply="```bash\ncat > f.py <<'X'\n" + 'print("hi")\n' * 1_000 + "X\n```", summary=None)
    a = Agent(model=chat(m), shell=Shell("o" * 20_000), system_prompt="s" * 30_000)
    a.config.step_limit = 30
    a.send("write the files")
    steps = len(m.prompts) - m.summaries
    assert steps == 30 and 2 <= m.summaries <= steps // SUMMARY_RETRY and max(m.sizes()) < 100_000


def test_after_a_failed_summary_a_request_over_the_cap_tries_the_summary_again_on_the_next_send():
    # 40 KB heredoc replies and 12 KB outputs: the newest 2 of each are over the cap without a summary. The summary
    # fails once, and the send is refused before any model call (so the call count can't advance past the wait);
    # the next send still tries the summary, and the session recovers without /compact
    class Flaky(Mech):
        fails = 1

        def answer(self, msgs):
            if "Summarise the conversation" in msgs[-1]["content"] and self.fails:
                self.fails -= 1
                raise _refused("mech timeout")
            return super().answer(msgs)

    m = Flaky(reply="```bash\ncat > f.py <<'X'\n" + 'print("hi")\n' * 2_857 + "X\n```")
    a = Agent(model=chat(m), shell=Shell("o" * 12_000), system_prompt="s" * 5_000)
    with pytest.raises(ContextTooLarge, match="over the 100000-byte limit"):
        a.send("write the files")
    assert m.fails == 0 and a.n_calls < a._summary_after  # failed, and still within the wait
    a.config.step_limit = 5
    a.send("continue")
    assert m.summaries >= 1 and max(m.sizes()) < 100_000


def test_long_unmaskable_replies_never_leave_the_session_stuck():
    # a 30 KB system prompt, ~30 KB heredoc replies, 20 KB outputs: the summary request is cut to fit, so the session
    # recovers, and /compact works in the same state
    m = Mech(reply="```bash\ncat > f.py <<'X'\n" + 'print("hi")\n' * 2_142 + "X\n```")
    a = Agent(model=chat(m), shell=Shell("o" * 20_000), system_prompt="s" * 30_000)
    a.config.step_limit = 30
    a.send("write the files")
    assert len(m.prompts) - m.summaries == 30 and m.summaries >= 1 and max(m.sizes()) < 100_000
    n = a.n_compactions
    a.compact()
    assert a.n_compactions == n + 1
    a.config.step_limit = 1
    a.send("continue")
    assert max(m.sizes()) < 100_000


def test_a_summary_request_that_would_be_over_the_cap_is_cut_to_fit():
    m = Mech(summary="S" * 20_000)  # and a summary over its limit is cut to it
    a = Agent(model=chat(m), shell=None, system_prompt="s" * 30_000)
    a._add({"role": "user", "content": "go"})
    for i in range(6):
        a._add({"role": "assistant", "content": f"reply {i} " + "x" * 30_000})
    assert len(json.dumps(a.messages)) > 200_000
    a.compact()
    (req,) = m.prompts
    assert len(json.dumps(req)) <= 90_000 and all(CUT_FOR_SUMMARY in x["content"] for x in req[2:-1])
    assert req[2]["content"].startswith("reply 0") and a.n_compactions == 1
    summary = a.messages[2]["content"]
    assert summary.startswith(SUMMARY_HEAD) and "the summary, cut to its limit" in summary
    assert len(summary) <= SUMMARY_MAX + len(SUMMARY_HEAD) + 1
    with pytest.raises(ContextTooLarge, match=r"the latest summary \(\d+\)"):  # named when it is part of the reason
        a.send("x" * 40_000)


def test_the_over_limit_error_says_what_already_ran_and_what_to_do():
    a = Agent(model=ScriptedModel([]), shell=None, system_prompt="s", config=AgentConfig(context_bytes=1_000))
    a._add({"role": "user", "content": "x" * 2_000})
    with pytest.raises(ContextTooLarge, match=r"did run: check balances or the history .* Start a new session\.$"):
        a._check_send()  # nothing a summary could cover: /compact isn't suggested
    a._add({"role": "assistant", "content": "y" * 100})
    a._add({"role": "user", "content": "z"})
    with pytest.raises(ContextTooLarge, match=r"Run /compact, or start a new session\.$"):
        a._check_send()


def test_a_user_message_that_looks_like_an_observation_is_never_masked():
    a = Agent(model=chat(Mech()), shell=None, system_prompt="s")
    paste = "<returncode>1</returncode> was in my CI log; here it is:\n" + "log line\n" * 2_000
    a._add({"role": "user", "content": "go"})
    a._add({"role": "user", "content": paste})
    for _ in range(12):
        a._add({"role": "assistant", "content": "```bash\nx\n```"})
        a._add(obs_msg("y" * 11_000))
    a._fit(UI())
    assert a.messages[2]["content"] == paste and is_request(a.messages[2])
    assert any(MASKED_RE.match(x["content"]) for x in a.messages if x.get("observation"))


def test_a_paste_that_fits_is_sent_verbatim_and_one_too_big_is_refused_unpaid():
    m = Mech(reply="noted")
    a = Agent(model=chat(m), shell=None, system_prompt="s" * 20_000)
    paste = "data " * 8_000 + "\nNow sum the column."  # 40 KB with a 20 KB system prompt: 60 KB fits the 90 KB budget
    assert a.send(paste) == "noted" and m.prompts[0][-1]["content"] == paste
    with pytest.raises(ContextTooLarge, match="save long text to a file"):
        a.send("x" * 150_000)
    assert len(m.prompts) == 1 and all(len(x["content"]) < 150_000 for x in a.messages)  # never sent, never logged


def test_a_system_prompt_that_leaves_too_little_room_fails_before_any_paid_call():
    m = Mech()
    a = Agent(model=chat(m), shell=None, system_prompt="s" * 70_000)
    with pytest.raises(ContextTooLarge, match="the system prompt is 70033 bytes"):  # as sent: the whole message
        a.send("hi")
    assert m.prompts == []


def test_every_request_is_size_checked_before_it_is_sent():
    calls = []
    a = Agent(
        model=ScriptedModel(calls.append), shell=None, system_prompt="s" * 500, config=AgentConfig(context_bytes=100)
    )
    with pytest.raises(ContextTooLarge, match="over the 100-byte limit"):
        a._query(a.messages)
    assert calls == []


def test_backends_without_a_request_cap_use_the_configured_bytes():
    a = Agent(model=ScriptedModel([]), shell=None, system_prompt="s" * 200_000)
    assert a._limits() == (400_000, 300_000, 40_000)
    a._add({"role": "user", "content": "go"})
    a._fit(UI())  # under 75% of 400,000 bytes: nothing masked, nothing summarised
    assert a.n_compactions == 0 and a.messages[-1]["content"] == "go"


def test_a_session_logged_by_0_1_2_still_replays_and_resumes(tmp_path):
    cut = {"role": "user", "content": "<returncode>0</returncode>\n<output>\nabc\n[cut to fit the context]"}
    old = [
        {"type": "message", "message": {"role": "system", "content": "old sys"}, "t": 0.0},
        {"type": "message", "message": {"role": "user", "content": "go"}, "t": 0.0},
        {"type": "message", "message": {"role": "assistant", "content": "```bash\nls\n```"}, "t": 1.0},
        {"type": "message", "message": cut, "t": 2.0},
        {"type": "compaction", "messages": [{"role": "system", "content": "old sys"}, cut], "t": 2.0},
        {"type": "state", "state": {"n_calls": 1, "n_turns": 1}, "t": 2.0},
    ]
    path = tmp_path / "old.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in old))
    a = Agent.resume(Session(path), ScriptedModel(["done"]), None, "new sys")
    assert a.messages == [{"role": "system", "content": "new sys"}, cut] and a.n_calls == 1
    assert a.send("again") == "done"


class Truncated(Mech):
    """The chat mech whose summary reply is cut off before it begins: paid, and its content is None."""

    def answer(self, msgs):
        text = super().answer(msgs)
        return None if "Summarise the conversation" in msgs[-1]["content"] else text


def _long_history(a):
    a._add({"role": "user", "content": "go"})
    for i in range(12):
        a._add({"role": "assistant", "content": f"{i}" + "x" * 8_000 + "END"})


def test_a_summary_delivered_empty_is_a_failed_summary_and_its_payment_is_counted(tmp_path):
    """A paid summary with no text keeps the history: no "None" summary replaces it, the call is counted, and the
    next summary waits SUMMARY_RETRY calls, as after an error."""
    m, infos = Truncated(), []
    model = chat(m, budget=1.0)
    a = Agent(model=model, shell=None, system_prompt="sys", session=Session.new(tmp_path))
    _long_history(a)
    before = list(a.messages)
    a.compact(UI(on_info=infos.append))
    assert a.messages == before and a.n_compactions == 0 and m.summaries == 1
    assert infos == [infos[0]] and "the summary failed, going on without it" in infos[0]
    assert "returned no text" in infos[0] and "compacted" not in " ".join(infos)
    assert model.spent == PRICE and a.n_calls == 1 and a._summary_after == 1 + SUMMARY_RETRY
    assert not any(e["type"] == "compaction" for e in a.session.events())


@pytest.mark.parametrize("summary", ["", "  \n", "None", "```bash\nls\n```"])
def test_an_empty_or_none_summary_is_a_failed_summary(summary):
    infos = []
    a = Agent(model=ScriptedModel([summary]), shell=None, system_prompt="sys")
    _long_history(a)
    before = list(a.messages)
    a.compact(UI(on_info=infos.append))
    assert a.messages == before and a.n_compactions == 0 and a.n_calls == 1
    assert infos == ["[ocb-agent] the summary failed, going on without it: the model returned no summary"]
    assert a._summary_after == 1 + SUMMARY_RETRY


def test_the_summary_request_leaves_the_model_room_to_answer_oldest_outputs_first():
    """A model with a bounded reply (the chat mech) keeps the summary request to its `summary_input_share` of the
    target: the oldest command outputs it covers become stubs first, and the newer ones stay whole when that is
    enough. A model without one (litellm:) keeps the whole target."""
    share = ConnectModel.summary_input_share
    assert share == 0.5

    def history(a):
        a._add({"role": "user", "content": "go"})
        for i in range(7):
            a._add({"role": "assistant", "content": f"```bash\ncmd {i}\n```"})
            a._add(obs_msg(f"out {i} " + "x" * 11_000))

    m = Mech()
    a = Agent(model=chat(m), shell=None, system_prompt="sys")
    history(a)
    assert len(json.dumps(a.messages)) > share * 90_000  # under the target, over the share
    a.compact()
    (req,) = m.prompts
    assert len(json.dumps(req)) <= share * 90_000 and a.n_compactions == 1
    outputs = [x["content"] for x in req if x["content"].startswith("<returncode>")]
    stubbed = [MASKED_RE.match(x) is not None for x in outputs]
    assert stubbed[0] and not stubbed[-1] and stubbed == sorted(stubbed, reverse=True)  # oldest first, newest whole
    assert not any(CUT_FOR_SUMMARY in x["content"] for x in req)  # stubs were enough: nothing cut

    sent = []

    class Unbounded(ScriptedModel):  # a litellm: model: no request cap, no share
        def query(self, messages, on_token=None):
            sent.append(messages)
            return super().query(messages, on_token)

    a = Agent(model=Unbounded(["SUMMARY: kept"]), shell=None, system_prompt="sys")
    history(a)
    a.compact()
    (req,) = sent
    assert not any(MASKED_RE.match(x["content"]) or CUT_FOR_SUMMARY in x["content"] for x in req)  # whole
