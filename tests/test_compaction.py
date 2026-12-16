"""Context management: one byte measure, tool output cut once on arrival, the fixed parts budgeted first, old outputs
masked before anything is summarised, and the request size checked before every send."""

import json
import os

import pytest

from olas_ocb_agent.agent import (
    MASKED_RE,
    OBSERVATION,
    SUMMARY_HEAD,
    UI,
    Agent,
    AgentConfig,
    Session,
    cut_output,
    mask,
)
from olas_ocb_agent.connect_client import ConnectError
from olas_ocb_agent.model import ContextTooLarge, MechModel, ModelError, ScriptedModel


class Mech:
    """A chat mech double: a summary request gets `summary` (or fails), any other gets `reply`. Records each prompt."""

    def __init__(self, reply="```bash\ncat big\n```", summary="SUMMARY: kept"):
        self.reply, self.summary, self.prompts, self.summaries = reply, summary, [], 0

    def call_tool(self, name, args):
        msgs = json.loads(args["prompt"])
        self.prompts.append(msgs)
        if "Summarise the conversation" in msgs[-1]["content"]:
            self.summaries += 1
            if self.summary is None:
                raise ConnectError("mech down")
            text = self.summary
        else:
            text = self.reply(msgs) if callable(self.reply) else self.reply
        return {"delivery_results": {"r": {"result": text}}, "payment": 1}

    def sizes(self):
        return [len(json.dumps(p)) for p in self.prompts]


class Shell:
    def __init__(self, output, home=None, rc=0):
        self.cwd, self.output, self.rc = "/", output, rc
        if home:
            self.home = str(home)

    def run(self, cmd):
        return {"output": self.output, "returncode": self.rc}


def obs(output, rc=0):
    return OBSERVATION.format(rc=rc, timeout="", output=output)


@pytest.mark.parametrize("unit", ["a", '"', "\n", "漢", "😀"])
def test_output_is_cut_to_its_head_and_tail_in_serialized_bytes(unit):
    text = "START" + unit * 50_000 + "END"
    out = cut_output(text, 12_000, "/w/.ocb-agent/outputs/x.txt")
    assert len(json.dumps(out)) - 2 <= 12_000 and out.startswith("START") and out.endswith("END")
    assert out.count("[... output cut") == 1 and "the full output is in /w/.ocb-agent/outputs/x.txt" in out
    assert cut_output("short", 12_000, None) == "short"
    assert "could not be saved" in cut_output(text, 1_000, None)


def test_a_long_output_is_cut_once_on_arrival_and_saved_in_full(tmp_path):
    full = "漢" * 30_000 + "\nERROR: execution reverted"  # ~180 KB as JSON: the error is on the last line
    replies = iter(["```bash\nrun\n```", "done"])
    m = Mech(reply=lambda msgs: next(replies))
    a = Agent(model=MechModel(m, tool="chat"), shell=Shell(full, home=tmp_path, rc=1), system_prompt="s")
    a.send("go")
    seen = a.messages[3]["content"]
    assert len(json.dumps(seen)) < 12_500 and "ERROR: execution reverted" in seen and seen.startswith("<returncode>1")
    (saved,) = (tmp_path / ".ocb-agent" / "outputs").iterdir()
    assert saved.read_text() == full and str(saved) in seen
    a.shell = Shell(full)  # no directory of its own: cut all the same, and the note says so
    assert "could not be saved" in a._observation(a.shell.run("x"))
    planted = tmp_path / "planted"
    planted.mkdir()
    a.shell = Shell(full, home=planted)
    os.symlink(tmp_path, planted / ".ocb-agent")  # a link the agent planted: never written through
    assert "could not be saved" in a._observation(a.shell.run("x"))


def test_old_outputs_are_masked_oldest_first_and_the_newest_two_kept(tmp_path):
    ids = [f"0x{i:040x}" for i in range(1, 6)] + ["0x" + "ab" * 32]
    m = Mech()
    a = Agent(model=MechModel(m, tool="chat"), shell=None, system_prompt="sys", session=Session.new(tmp_path))
    a._add({"role": "user", "content": "go"})
    for i in range(9):
        a._add({"role": "assistant", "content": f"```bash\ncmd {i}\n```"})
        a._add({"role": "user", "content": obs(f"{ids[0]} {ids[0]} {' '.join(ids[1:])}\n" + "x" * 11_000, rc=i % 2)})
    a._add({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {}}]})
    a._add({"role": "tool", "tool_call_id": "c1", "content": obs("y" * 11_000)})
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
        a._add({"role": "user", "content": obs("z" * 11_000)})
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
    a = Agent(model=MechModel(m, tool="chat"), shell=Shell(out), system_prompt=sys, session=Session.new(tmp_path))
    a.config.step_limit = 60
    a.send("go")
    masks = [e for e in a.session.events() if e["type"] == "mask"]
    assert len(m.prompts) == 60 and max(m.sizes()) < 100_000 and m.summaries == 0
    assert 1 <= len(masks) <= 60 // 2  # a rare, large step, not a trim every step
    assert Session(a.session.path).replay()[0] == a.messages


def test_a_summary_keeps_the_first_task_the_latest_message_and_itself_verbatim(tmp_path):
    # a 30 KB system prompt and replies too long to mask: only a summary makes room, and it never wipes the summary
    m = Mech(reply="```bash\necho " + "y" * 8_000 + "\n```")
    sess = Session.new(tmp_path)
    a = Agent(model=MechModel(m, tool="chat"), shell=Shell("ok"), system_prompt="s" * 30_000, session=sess)
    a.config.step_limit = 3
    a.send("first task")
    a.config.step_limit = 20
    a.send("latest instruction")
    assert a.n_compactions >= 2 and m.summaries == a.n_compactions and max(m.sizes()) < 100_000
    head = [x["content"] for x in a.messages[1:5]]
    assert head == ["first task", "latest instruction", f"{SUMMARY_HEAD}\nSUMMARY: kept", head[3]]
    assert Session(sess.path).replay()[0] == a.messages


def test_a_failed_summary_goes_on_with_the_masked_history(tmp_path):
    m = Mech(summary=None)
    infos = []
    a = Agent(model=MechModel(m, tool="chat"), shell=None, system_prompt="sys")
    a._add({"role": "user", "content": "go"})
    for _ in range(12):
        a._add({"role": "assistant", "content": "x" * 8_000})
    before = list(a.messages)
    a._fit(UI(on_info=infos.append))
    assert m.summaries == 1 and a.messages == before and a.n_compactions == 0
    assert "the summary failed, going on without it" in infos[0]


def test_a_paste_that_fits_is_sent_verbatim_and_one_too_big_is_refused_unpaid():
    m = Mech(reply="noted")
    a = Agent(model=MechModel(m, tool="chat"), shell=None, system_prompt="s" * 20_000)
    paste = "data " * 8_000 + "\nNow sum the column."  # 40 KB with a 20 KB system prompt: 60 KB fits the 90 KB budget
    assert a.send(paste) == "noted" and m.prompts[0][-1]["content"] == paste
    with pytest.raises(ContextTooLarge, match="save long text to a file"):
        a.send("x" * 150_000)
    assert len(m.prompts) == 1 and all(len(x["content"]) < 150_000 for x in a.messages)  # never sent, never logged
    with pytest.raises(ModelError, match="not sent"):  # MechModel's own refusal stays, behind the agent's
        MechModel(m, tool="chat").query([{"role": "user", "content": "漢" * 20_000}])


def test_a_system_prompt_that_leaves_too_little_room_fails_before_any_paid_call():
    m = Mech()
    a = Agent(model=MechModel(m, tool="chat"), shell=None, system_prompt="s" * 70_000)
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
