"""What a harness provides so its sessions can use tree compaction.

A harness supports tree compaction by implementing CompactionSource for its
sessions; support.SOURCES maps the harness family to that implementation
(Claude: sources/claude). A harness whose adapter reads its sessions in mv2's
normalized form needs only a descriptor over sources/normalized, which reads,
builds and renders the same way for every such harness. A source module may also
declare SECTION_OPTIONS ({key: (check, default)}): settings its harnesses'
sections take beside enabled, default and builder, known only for harnesses of
its family and read as config.Settings.options. The generic code in engine/ calls only the members
below; reading a native transcript, running a model and installing the result
stay in the harness's own source.

The rest of a harness's integration goes through the plugin API. Its launches
get the plugin's harness directory from the manifest (Claude: claude/) and
plugin.py's launch contribution (Claude: MV2_COMPACTION=1 and a PreCompact
guard). That harness side runs the helper actions
(`python -m multiverse.plugins run compaction ACTION`): `install` when the
session compacts, `background --turn-ended MARKER` when a turn ends, `status`
for the status-line item, and `guard` to refuse the harness's own compaction
while tree compaction is on. After an install, the harness must be able to
tell the rows it added from the conversation (`turns()` leaves them out); each
install's payload is kept in the agent's compaction directory for that.
"""
from dataclasses import dataclass
from typing import Any, Protocol

from .model import Entry, Turn


class MergeError(Exception):
    """One merge step failed; `kind` says whether waiting can help.

    rate_limit   the model was rate limited, overloaded or failed transiently:
                 wait and retry the same step
    usage_limit  the account's usage limit is reached: a retry soon cannot help
    refused      the model refused the merge
    invalid      the reply was not a usable merge
    cannot_run   the harness cannot run this merge as it is (the context is too long, a request it refuses before
                 sending, the harness unavailable): a retry cannot help
    cancelled    the build was cancelled while the merge ran: the build stops, no failure
    failed       anything else: the harness timed out or crashed
    """
    KINDS = ('rate_limit', 'usage_limit', 'refused', 'invalid', 'cannot_run', 'cancelled', 'failed')

    def __init__(self, kind: str, message: str, retry_after: float | None = None, flagged: str | None = None):
        if kind not in self.KINDS:
            raise ValueError(f'Unknown merge error kind: {kind}')
        super().__init__(message)
        # flagged: a refusal by the model's safeguards rather than the model itself, named as the harness names them
        # ("Sonnet 5.5"), for the notice; None for a refusal the harness doesn't say more about
        self.kind, self.retry_after, self.flagged = kind, retry_after, flagged


@dataclass(frozen=True)
class Merge:
    """Collapse frontier[start:end] into one node with this summary."""
    start: int
    end: int
    summary: str


@dataclass
class Part:
    """One piece of a span summary's context (levels.py): an earlier summary already headed as it is delivered
    (`text`), or a turn shown at its tree's root (`turn`: its prompt, then its root)."""
    text: str | None = None
    turn: Turn | None = None


class CompactionSource(Protocol):
    """One session's transcript and model, as compaction needs them."""

    harness: str
    # Whether render() can deliver prompt images; when it cannot, every prompt's
    # images are left out and the budget spends nothing on them.
    keeps_images: bool
    # This harness's builder settings where the settings file gives none, in the
    # file's shape: its model, fallback model and effort, and its own options.
    builder_defaults: dict

    def check_builder(self, builder: Any) -> None:
        """Raise ValueError naming the field when this harness cannot build trees with `builder`."""
        ...

    def fallback_problem(self, builder: Any) -> str | None:
        """Why `builder.fallback_model` won't run on this harness now, as a clause for the person ("the backup model X
        isn't allowed here. Add it to ..."), or None when it will or that can't be told. Asked before a refused turn
        switches to it: the turn then fails with the refusal, and its notice and build.log say why."""
        ...

    def unavailable(self) -> str | None:
        """Why this session cannot install a compaction (its harness integration is off), or None."""
        ...

    def session_id(self) -> str | None:
        """The harness's id for the session this source reads (Claude: mv2's recorded session id), or None."""

    def turns(self, live: Any = None, patient: bool = True) -> list[Turn]:
        """The whole conversation, oldest turn first, as it was before any compaction.

        `patient`: when the harness refuses the read only for a moment, wait it out
        for a while (a compaction, the background builder); False reads once and
        fails at once, for a best-effort read that someone waits on under a limit
        (a status refresh, a screen).

        `live`, when given, is what the harness's install trigger passed in about
        the session as it is live (see verify): the conversation is then the live
        session's, with what the harness stored after the newest message `live`
        names, and without a branch the session rewound away.

        Rows that a compaction added (summaries, copies of kept rows) are left
        out, so turns and their leaves keep the same identity across compactions.
        A turn that is not conversation (Claude: a display-only command such as
        `/compact`) is marked `dropped` with the reason; compaction never builds,
        keeps or renders it.
        """
        ...

    def completed(self, turns: list[Turn], marker: str | None) -> list[Turn]:
        """The turns known to have finished, oldest first.

        `marker` is what the harness's turn-end signal passed to the background
        builder, opaque here (for Claude, when the turn ended, in milliseconds).
        Every turn up to the one it names has ended. Without a marker, every
        turn but the newest, which may still be running. A turn the harness is
        still storing (storing()) is left out until it is whole.
        """
        ...

    def ended(self, turns: list[Turn], marker: str | None) -> list[Turn]:
        """The turns the turn-end marker says have ended, whether or not the harness has stored all of each yet
        (completed() asks that too). Which span summaries a compaction uses counts these: a read that stops at the
        live session's last message can miss the row that says the newest turn is whole."""
        ...

    def storing(self, turns: list[Turn], marker: str | None) -> bool:
        """Whether a turn the marker says has ended is still being written to the transcript.

        A harness may store a turn's last rows after its turn-end signal (Claude
        writes the final reply and its turn_duration row after the Stop hooks);
        completed() leaves such a turn out until it is whole, and the builder
        waits for it.
        """
        ...

    def merge(self, turn: Turn, frontier: list[Entry], builder: Any) -> Merge:
        """Ask the model for the next merge of this turn's frontier.

        `builder` is this harness's builder settings (config.Builder: its
        model, effort and own options, checked by check_builder). Raises
        MergeError; never retries itself beyond the harness's own short
        transport retries.
        """
        ...

    def summarize(self, parts: list[Part], instruction: str, system: str, builder: Any) -> str:
        """Ask the model for a span summary: `parts` in order as the conversation, `instruction` after them, under
        the `system` prompt. Returns the reply's text (levels.py reads the summary from it). Raises MergeError as
        merge() does."""
        ...

    def verify(self, offered: Any) -> None:
        """Raise pipeline.Uncovered when the turns just read do not cover the live session.

        `offered` is what the harness's install trigger passed in about the
        session as it is live (for Claude, the session.compact hook's messages).
        A record with a gap, or live messages it does not hold, means installing
        would drop part of the conversation, so the compaction fails, saying
        why and what would let the session compact again; the harness's own
        compaction never runs in its place. Called after turns(), before
        anything is built.
        """

    def render(self, turns: list[Turn], frontiers: dict[str, list[Entry]], offered: Any,
               images: set[str], summaries: list[str] = ()) -> dict[str, Any]:
        """The harness's installable form of the compacted conversation.

        `summaries` come first: the span summaries standing for the oldest
        turns, each headed as levels.message() heads it, each a user message.
        `turns` are the turns that stay (dropped ones are not passed);
        `frontiers` maps each to the entries it keeps, and `images` names the
        turns whose prompt keeps its images (the others are noted as omitted).
        `offered` is what the harness's install trigger passed in (for Claude,
        the rows it may keep).
        The result is stored as the install's payload and must include
        `messages`, which the install streams to the trigger, and `count`, the
        number of rows the harness will store for them.
        """
        ...

    def cancel(self) -> None:
        """Stop any model call in progress; called from another thread."""
        ...
