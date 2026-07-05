"""AD style guideline corpus for the critic agent's RAG index.

The plan (§2, "Critic agent + RAG") calls for indexing "the ACB Audio
Description Project style guidelines," but that document
(`adp.acb.org/docs/ADP_Standards.pdf`) is no longer hosted -- the ADP's
old guidelines page (`acb.org/adp/guidelines.html`) is also gone, and
web.archive.org isn't reachable from this environment. Substituted with
two live, publicly published sources covering the same ground (priority
of content, timing relative to dialogue/action, objectivity, style):
Amazon Prime Video's public Audio Description Style Guide (v. 04/2024)
and DCMP's Audio Description Tip Sheet. Confirmed with the user before
using these as the substitute corpus.

Each rule is chunked at the sub-section level (e.g. "4.2", "2.6") so
retrieval can cite a specific rule, matching the critic's
`{pass|revise, cited_rule, reason}` output shape.
"""

from __future__ import annotations

from typing import TypedDict


class Rule(TypedDict):
    rule_id: str
    source: str
    section: str
    text: str


RULES: list[Rule] = [
    {
        "rule_id": "pv-2.1",
        "source": "Prime Video AD Style Guide",
        "section": "2.1 Tense",
        "text": "AD must always be written in the present tense. No exceptions. Even during flashbacks, the tense should always stay present.",
    },
    {
        "rule_id": "pv-2.2",
        "source": "Prime Video AD Style Guide",
        "section": "2.2 Person",
        "text": "AD should always be written in the third person. AD should not try to be another character in the program. The one exception is when a character breaks the 4th wall and addresses the audience.",
    },
    {
        "rule_id": "pv-2.3",
        "source": "Prime Video AD Style Guide",
        "section": "2.3 Characters",
        "text": "Be as detailed as you can with characters as time allows. Characters should not be identified by name until they are named in the program, and sometimes a character might never be named.",
    },
    {
        "rule_id": "pv-2.4",
        "source": "Prime Video AD Style Guide",
        "section": "2.4 Age",
        "text": "It's best not to be specific about age unless it's plot-relevant and revealed in the program. Prefer 'a woman in her twenties' over 'a 28-year-old woman.'",
    },
    {
        "rule_id": "pv-2.5",
        "source": "Prime Video AD Style Guide",
        "section": "2.5 Physical characteristics",
        "text": "Incorporate as many characteristics as time allows to help create a visual image: hair color, height, the way a character dresses, stands, walks, etc.",
    },
    {
        "rule_id": "pv-2.6",
        "source": "Prime Video AD Style Guide",
        "section": "2.6 Gender",
        "text": "If the gender of a character is not known, use 'they/them.' Be aware that 'they' can be ambiguous with a group in a scene -- write more clearly if so.",
    },
    {
        "rule_id": "pv-2.9",
        "source": "Prime Video AD Style Guide",
        "section": "2.9 Locations",
        "text": "Locations are essential and can play a key role in a story. Note landmarks, neighborhoods, or settings that establish where a scene takes place.",
    },
    {
        "rule_id": "pv-2.10",
        "source": "Prime Video AD Style Guide",
        "section": "2.10 Scene/Time Changes",
        "text": "It is important to note when a scene changes to avoid confusing the viewer, including time of day. Ambiguous transitions between locations should be clarified (e.g. 'Elsewhere, ...').",
    },
    {
        "rule_id": "pv-2.11",
        "source": "Prime Video AD Style Guide",
        "section": "2.11 Colors/Textures",
        "text": "Use colors and textures if these enable a fuller, more detailed description that helps set a tone or mood.",
    },
    {
        "rule_id": "pv-3.1",
        "source": "Prime Video AD Style Guide",
        "section": "3.1 Adverbs",
        "text": "Adverbs are fine to use but don't overuse them. Prefer a more specific verb that conveys the nuance of the action (e.g. 'strolls' or 'trudges' instead of 'walks slowly').",
    },
    {
        "rule_id": "pv-3.2",
        "source": "Prime Video AD Style Guide",
        "section": "3.2 Don't assign an emotion",
        "text": "Avoid words for character emotions such as 'happy' or 'sad.' Instead describe facial expressions or physical behavior that conveys the emotion, e.g. 'clenched fists' or 'a smile stretches across his face.'",
    },
    {
        "rule_id": "pv-3.3",
        "source": "Prime Video AD Style Guide",
        "section": "3.3 Editorializing",
        "text": "Avoid editorializing or asserting a character's intentions or reasons, e.g. 'he leaves a note so she won't worry' assumes intent that isn't described objectively.",
    },
    {
        "rule_id": "pv-4.1",
        "source": "Prime Video AD Style Guide",
        "section": "4.1 Time constraints",
        "text": "Don't squeeze in a description if it adds nothing to the understanding of a scene.",
    },
    {
        "rule_id": "pv-4.2",
        "source": "Prime Video AD Style Guide",
        "section": "4.2 Describe with the action",
        "text": "The description should be read as the action occurs, not before or after. Do not lump multiple actions together. Do not spoil a surprise by describing an action or sound effect before it happens.",
    },
    {
        "rule_id": "pv-4.3",
        "source": "Prime Video AD Style Guide",
        "section": "4.3 Silence",
        "text": "Silence is okay; standard practice is that pauses should not last longer than 20 seconds, but AD doesn't have to fill in every pause.",
    },
    {
        "rule_id": "pv-4.4",
        "source": "Prime Video AD Style Guide",
        "section": "4.4 Avoid overlapping story-point dialogue",
        "text": "The AD should not overlap with character dialogue unless a description is critical to understanding the character's actions. Prefer shorter phrasing when time is tight over cutting into dialogue.",
    },
    {
        "rule_id": "pv-6.1",
        "source": "Prime Video AD Style Guide",
        "section": "6.1 Sentence flow",
        "text": "Avoid writing short choppy sentences in a row. Combine related actions into a single flowing sentence where natural.",
    },
    {
        "rule_id": "pv-6.3",
        "source": "Prime Video AD Style Guide",
        "section": "6.3 Active voice",
        "text": "Avoid passive language. Keep the writing dynamic.",
    },
    {
        "rule_id": "pv-6.6",
        "source": "Prime Video AD Style Guide",
        "section": "6.6 Avoid filmic terms",
        "text": "Avoid camera movements and filmic terms (e.g. 'the camera pans') unless a stylistic choice made by the director needs to be called out.",
    },
    {
        "rule_id": "dcmp-describe-what-you-see",
        "source": "DCMP Audio Description Tip Sheet",
        "section": "Primary rule",
        "text": "Describe what you see. Focus on essential visual elements needed to understand the content, progressing from general to specific.",
    },
    {
        "rule_id": "dcmp-objective-style",
        "source": "DCMP Audio Description Tip Sheet",
        "section": "How to describe",
        "text": "Use present tense, active voice, third-person narrative. Describe observable gestures without emotional interpretation. Use complete sentences and objective language.",
    },
    {
        "rule_id": "dcmp-audio-priority",
        "source": "DCMP Audio Description Tip Sheet",
        "section": "How to describe",
        "text": "Avoid describing over essential program audio. Deliver descriptions before or during -- never after -- the relevant visuals. Clarify non-obvious sound sources.",
    },
]
