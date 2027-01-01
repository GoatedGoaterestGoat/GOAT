"""Codex uses mv2's normalized turns for both tree building and the replacement."""
from multiverse.plugins import api

from .normalized import NormalizedCompaction

OPT_IN = True
BUILDER_DEFAULTS = {}  # The person chooses which model may build trees.


def _trigger_percent(value, where):
    if type(value) is not int or not 1 <= value <= 75:
        raise ValueError(f'{where} must be a whole number from 1 to 75')
    return value


SECTION_OPTIONS = {'trigger_percent': (_trigger_percent, 65)}


def _check_model(harness, model, effort):
    result = harness.check(model, effort=effort)
    if not result.ok:
        raise ValueError(f'model {model!r}: {result.reason or "unavailable on this harness"}')
    return result.model or model


def _fallback(builder, harness, primary):
    if not builder.fallback_model:
        return None
    try:
        backup = _check_model(harness, builder.fallback_model, builder.effort)
    except ValueError as error:
        return str(error)
    if backup == primary:
        return f'{builder.fallback_model} resolves to the primary model {primary}'
    return None


def check_builder(builder, harness=None, notes=None):
    """Validate the primary before launch. A broken backup only affects a refused turn."""
    if not isinstance(builder.model, str) or not builder.model.strip():
        raise ValueError('model: choose the Codex model that builds trees')
    if builder.transport_retries is not None and notes is not None:
        notes.append('transport_retries is ignored for Codex. Use turn_retries for failed turns.')
    if harness is not None:
        primary = _check_model(harness, builder.model, builder.effort)
        if notes is not None and (why := _fallback(builder, harness, primary)):
            notes.append(f'fallback_model will be skipped because {why}')


class CodexCompaction(NormalizedCompaction):
    harness = 'codex'
    builder_defaults = BUILDER_DEFAULTS
    _check = staticmethod(check_builder)

    def fallback_problem(self, builder):
        try:
            harness = self._harness()
            if not harness:
                return 'cannot check the Codex builder for this agent'
            primary = _check_model(harness, builder.model, builder.effort)
        except ValueError as error:  # Includes api.AccessDenied and api.ModelsUnavailable.
            return f'cannot check Codex builder {builder.model!r}: {error}'
        return _fallback(builder, harness, primary)

    def run_once(self, messages, **request):
        # The shared merge builder passes this option even to runners without transport retries.
        request.pop('transport_retries', None)
        return super().run_once(messages, **request)
