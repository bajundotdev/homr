"""
Short fragments of a score: one part, one or two bars, beginning as a hand sketch of those bars
would. The fragment is a MusicXML score of its own, so that both the picture (drawn by Verovio)
and the label (the tokens of its MusicXML) come from it.
"""

import copy
import xml.etree.ElementTree as ET

import numpy as np

BARS = (1, 2)
# What a fragment's first bar carries over from the bars before it, in the order MusicXML wants
# them. The time signature only where the fragment's own first bar declares it, as print shows it
# only at the start of the piece and where it changes
_CARRIED = ("divisions", "key", "time", "staves", "clef", "transpose")
# Directions which are part of the labels (or drawn and unlabelled, as before); the rest is text
_KEPT_DIRECTIONS = {"dynamics", "octave-shift", "wedge"}
# Everything above the parts which Verovio may write on the page
_SCORE_HEADER = (
    "work",
    "movement-number",
    "movement-title",
    "identification",
    "defaults",
    "credit",
)
# Text in a bar which the labels leave out
_TEXT_IN_MEASURE = ("print", "harmony", "figured-bass")
_NOTE_CONTENT = ("note", "backup", "forward")


def plan_fragments(measures: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """
    (first bar, number of bars) of fragments of one or two bars, one after the other through
    a part of the given number of bars; each fragment's length is drawn with the rng, half and
    half, the last one cut to the bars left.
    """
    plan: list[tuple[int, int]] = []
    position = 0
    while position < measures:
        count = min(int(rng.choice(BARS)), measures - position)
        plan.append((position, count))
        position += count
    return plan


def cut_fragment(root: ET.Element, part: int, start: int, count: int) -> str:
    """
    The score of `count` bars from bar `start` (0 = the first) of one part, as MusicXML text:
    only that part, its bars numbered from 1, the divisions, key and clef in force put at the
    front of the first bar (and the time signature if that bar declares one), without lyrics,
    chord symbols, text directions, page layout or part names.
    """
    root = copy.deepcopy(root)
    for tag in _SCORE_HEADER:
        for element in root.findall(tag):
            root.remove(element)
    parts = root.findall("part")
    kept = parts[part]
    for other in parts:
        if other is not kept:
            root.remove(other)
    part_list = root.find("part-list")
    if part_list is not None:
        for entry in list(part_list):
            if entry.tag != "score-part" or entry.get("id") != kept.get("id"):
                part_list.remove(entry)
        for score_part in part_list.findall("score-part"):
            for name in list(score_part):
                if name.tag.startswith(("part-name", "part-abbreviation")):
                    score_part.remove(name)
            score_part.insert(0, ET.Element("part-name"))
    measures = kept.findall("measure")
    for measure in measures:
        kept.remove(measure)
    selected = measures[start : start + count]
    selected[0].insert(0, _attributes_in_force(measures, start))
    for number, measure in enumerate(selected, start=1):
        measure.set("number", str(number))
        _leave_out_text(measure)
        kept.append(measure)
    return ET.tostring(root, encoding="unicode")


def _attributes_in_force(measures: list[ET.Element], start: int) -> ET.Element:
    """
    One <attributes> with what is in force at the start of bar `start`: the latest of each kind
    from the bars before it, overridden by the attributes at the start of that bar, which are
    taken out of it. The time signature only if bar `start` declares one.
    """
    in_force: dict[str, ET.Element] = {}
    for measure in measures[:start]:
        for attributes in measure.iter("attributes"):
            for child in attributes:
                if child.tag in _CARRIED:
                    in_force[child.tag] = copy.deepcopy(child)
    in_force.pop("time", None)
    first = measures[start]
    for element in list(first):
        if element.tag in _NOTE_CONTENT:
            break
        if element.tag != "attributes":
            continue
        for child in list(element):
            if child.tag in _CARRIED:
                in_force[child.tag] = child
                element.remove(child)
        if len(element) == 0:
            first.remove(element)
    if "clef" not in in_force:  # MusicXML's default, made visible as a sketch draws it
        clef = ET.Element("clef")
        ET.SubElement(clef, "sign").text = "G"
        ET.SubElement(clef, "line").text = "2"
        in_force["clef"] = clef
    result = ET.Element("attributes")
    for tag in _CARRIED:
        if tag in in_force:
            result.append(in_force[tag])
    return result


def _leave_out_text(measure: ET.Element) -> None:
    for element in list(measure):
        if element.tag in _TEXT_IN_MEASURE:
            measure.remove(element)
        elif element.tag == "direction":
            for direction_type in element.findall("direction-type"):
                if not any(child.tag in _KEPT_DIRECTIONS for child in direction_type):
                    element.remove(direction_type)
            if element.find("direction-type") is None:
                measure.remove(element)
        elif element.tag == "barline":
            for ending in element.findall("ending"):
                element.remove(ending)
    for note in measure.findall("note"):
        for lyric in note.findall("lyric"):
            note.remove(lyric)
