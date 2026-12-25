"""The prompts of the adjust experiment's runs (scripts/adjust_runs.py, adjust_variants.py)."""

COMMON = """You are finishing one photograph. The attached picture is an automatic edit of a camera raw, made to imitate how one photographer finishes their pictures. It is often good and sometimes off: too dark or bright, too warm (especially indoors under lamps) or too cool, a green or magenta cast. Your job is to choose corrections so that it looks the way that photographer would most likely have finished it: natural, believable colour and skin, well judged brightness, keeping the mood of the light (an evening or a lamp-lit room need not be made neutral noon). If it already looks right, leave every setting at 0: a needless change is worse than none.
Controls: brightness (stops, -2..2), warmth (-1..1, stops red gains over blue), tint (-1..1, positive magenta). Typical useful corrections are 0.1 to 0.6."""
LOCAL = """
You also have local edits (`local`): the same three controls and a contrast (-1..1) inside a mask: the detected faces, an ellipse you place (the subject, a window, a lamp), a gradient (a sky, a floor), or a tonal range (shadows, highlights). Set the global three first, then use local edits where one part needs something the rest does not (a dark face, a blown or dull background, a lamp's orange patch). Soft, modest edits; check for halos and visible mask edges."""
BOLD = """
Be decisive. On pictures like these the automatic edit is often clearly wrong: the photographer's own finish differs from it by about half a stop of brightness and 0.4 of warmth on a typical picture, and sometimes by a stop or more. Leaving everything near 0 is usually a mistake. Ask what a good photographer would do with this picture (how light the subject should be, what the true colour of the whites and skin is), try a strong setting and compare it with a weaker one before you choose."""
MUSTLOCAL = """
Look at each part of the picture separately (subject or faces, background, bright areas, dark areas) and use at least one local edit where any part needs it; try at least two different looks."""
END = dict(
    iterate="\nUse `apply` to see the result of your settings and adjust until satisfied (a few looks, at most 6), then call `finish` with the chosen settings, then `Complete`. Use no other tools.",
    once="\nYou get one answer and will not see the result: call `finish` with your settings, then `Complete`. Use no other tools.",
)


PRE = """You are preparing one photograph for an automatic edit that imitates how one photographer finishes their pictures. The edit works best from a neutral, well exposed input, and you can correct that input: brightness (stops, -2..2), warmth (-1..1, stops red gains over blue) and tint (-1..1, positive magenta). Your aim is a final picture that looks the way that photographer would have finished it: natural believable colour and skin, well judged brightness, keeping the mood of the light. Corrections of 0.3 to 1 are often needed; 0 is right when it already is."""
FIRST = dict(
    pre=(
        "looked.png",
        PRE
        + "\nThe attached picture is the automatic edit of the uncorrected input. `apply` shows the edit of your corrected input (the edit reacts to the input, so a change may come through weaker or differently).",
        "Here is the automatic edit with no correction.",
    ),
    neut=(
        "neutral.png",
        PRE
        + "\nThe attached picture is the input itself, before the edit. Choose the correction that makes it neutral and well exposed: true whites and skin, sensible brightness.",
        "Here is the input.",
    ),
)

RICH = """
You also have contrast, shadows, highlights and saturation (each -1..1), applied after the other three."""
