"""
Restores duplets: two notes in the time of three, e.g. two eighths which fill a beat of 6/8.

The transformer has no token for them, it reads the two eighths as plain ones and the
measure ends up short by one eighth per duplet. The "2" above them isn't read either,
but it isn't needed: the beams are, and in a compound meter notes are beamed by the beat.
Two notes which have a beam to themselves and start on a beat are a duplet if the
measure is exactly as long as its meter says once they are played as one.
"""

from collections.abc import Iterable
from fractions import Fraction
from itertools import combinations

from homr.music_xml.tokens import SymbolChord, length
from homr.transformer.vocabulary import EncodedSymbol, split_slur_and_beam

# The notes of a beam which are played as duplets, each with its start without any duplets
_Beam = list[tuple[Fraction, list[EncodedSymbol]]]

_NOTES_PER_BEAT = 3
# More beams than this in a measure aren't tried, so that the combinations stay few
_MAX_BEAMS = 8


def is_compound(beats: int, beat_type: int) -> bool:
    """Whether the beats are dotted notes whose parts are beamed, e.g. 6/8, 9/8 and 12/8."""
    return beat_type >= 8 and beats % _NOTES_PER_BEAT == 0  # noqa: PLR2004


def restore_duplets(
    groups: Iterable[SymbolChord], beats: int, beat_type: int, ends_section: bool = False
) -> bool:
    """
    Marks the duplets of one measure. A measure at the end of a section can be short as
    it makes up for a pickup, so there one missing note alone doesn't tell a duplet.

    Returns if there were any.
    """
    if not is_compound(beats, beat_type):
        return False
    measure = [group.timed() for group in groups if group.is_notes()]
    measure = [timed for timed in measure if timed]
    if not measure:
        return False
    found = False
    for position in sorted({symbol.position for symbol in measure[0]}):
        notes = [[s for s in timed if s.position == position] for timed in measure]
        duplets = _find_duplets([n for n in notes if n], beats, beat_type)
        if len(duplets) == 1 and ends_section:
            continue
        for duplet in duplets:
            found = True
            for symbol in duplet:
                symbol.make_duplet()
    return found


def _find_duplets(
    voice: list[list[EncodedSymbol]], beats: int, beat_type: int
) -> list[list[EncodedSymbol]]:
    """The notes of every duplet in a voice which sounds through the whole measure."""
    note = Fraction(1, beat_type)
    clock = Fraction(0)
    starts = []
    for chord in voice:
        starts.append(clock)
        lengths = {length(symbol) for symbol in chord}
        if len(lengths) != 1:
            return []  # two voices in one, it isn't clear how long they are
        clock += lengths.pop()
    missing = (Fraction(beats, beat_type) - clock) / note
    if missing.denominator != 1 or missing <= 0:
        return []
    beams = _beams_of_plain_notes(voice, starts, note)
    if len(beams) > _MAX_BEAMS:
        return []
    fitting = [
        chosen
        for size in range(1, len(beams) + 1)
        for chosen in combinations(beams, size)
        if sum(len(beam) // 2 for beam in chosen) == missing and _starts_on_beats(chosen, note)
    ]
    if not fitting:
        return []
    # Two duplets can share a beam, but two notes with a beam of their own are the rule
    fewest = min(_count_long(chosen) for chosen in fitting)
    best = [chosen for chosen in fitting if _count_long(chosen) == fewest]
    if len(best) != 1:
        return []
    return [
        first + second
        for beam in best[0]
        for (_, first), (_, second) in zip(beam[::2], beam[1::2], strict=True)
    ]


def _count_long(beams: tuple[_Beam, ...]) -> int:
    return sum(len(beam) > 2 for beam in beams)  # noqa: PLR2004


def _starts_on_beats(beams: tuple[_Beam, ...], note: Fraction) -> bool:
    """Every duplet takes a note more than it was read with, which moves what follows."""
    added = 0
    for beam in beams:
        for start, _ in beam[::2]:
            if (start / note + added) % _NOTES_PER_BEAT != 0:
                return False
            added += 1
    return True


def _beams_of_plain_notes(
    voice: list[list[EncodedSymbol]], starts: list[Fraction], note: Fraction
) -> list[_Beam]:
    """The complete beams which hold an even number of notes, all of the given value."""
    result: list[_Beam] = []
    beam: _Beam | None = None
    for start, chord in zip(starts, voice, strict=True):
        state = next((s for s in map(_beam_state, chord) if s is not None), None)
        if state == "beamStart":
            beam = []
        if beam is None:
            continue
        if state is None:
            beam = None
            continue
        beam.append((start, chord))
        if state == "beamStop":
            if len(beam) % 2 == 0 and all(
                length(s) == note and s.get_duration().dots == 0 for _, c in beam for s in c
            ):
                result.append(beam)
            beam = None
    return result


def _beam_state(symbol: EncodedSymbol) -> str | None:
    _, beam = split_slur_and_beam(symbol.slur)
    return beam if beam.startswith("beam") else None
